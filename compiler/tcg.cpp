// Independent MLIR20 executable: no Triton/Python dynamic-library boundary.
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/FormatVariadic.h"
#include <functional>
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace tcg {
class TCGDialect : public mlir::Dialect {
public:
  explicit TCGDialect(mlir::MLIRContext *ctx);
  static llvm::StringRef getDialectNamespace() { return "tcg"; }
};
}
#define GET_OP_CLASSES
#include "TCGOps.h.inc"
#define GET_OP_CLASSES
#include "TCGOps.cpp.inc"

using namespace mlir;
namespace tcg {
struct ValueLess {
  bool operator()(Value a, Value b) const {
    return std::less<const void *>()(a.getAsOpaquePointer(), b.getAsOpaquePointer());
  }
};
TCGDialect::TCGDialect(MLIRContext *ctx)
    : Dialect(getDialectNamespace(), ctx, TypeID::get<TCGDialect>()) {
  addOperations<
#define GET_OP_LIST
#include "TCGOps.cpp.inc"
      >();
}

static std::string name(Operation *op) {
  return op->getName().getStringRef().drop_front(4).str();
}
static bool tensorOp(Operation *op) {
  return isa<AddOp, SubOp, MulOp, DivOp, NegOp, ReluOp, ExpOp, SumOp,
             AmaxOp, MatmulOp, SiluOp, RMSNormOp>(op);
}
static bool pointwise(Operation *op) {
  return isa<AddOp, SubOp, MulOp, DivOp, NegOp, ReluOp, ExpOp, SiluOp>(op);
}
static bool reduction(Operation *op) { return isa<SumOp, AmaxOp>(op); }
static bool validID(llvm::StringRef id) {
  static const std::regex pattern("[A-Za-z_][A-Za-z0-9_]*");
  return std::regex_match(id.str(), pattern);
}
static LogicalResult checkID(Operation *op) {
  auto id = op->getAttrOfType<StringAttr>("id");
  if (!id || !validID(id.getValue()))
    return op->emitOpError("requires a valid string id attribute");
  return success();
}
static bool validTensor(Type t) {
  auto r = dyn_cast<RankedTensorType>(t);
  if (!r || r.getRank() < 1 || r.getRank() > 4 || !r.hasStaticShape())
    return false;
  for (auto n : r.getShape())
    if (n <= 0) return false;
  Type e = r.getElementType();
  return e.isF16() || e.isBF16() || e.isF32();
}
static SmallVector<int64_t> shape(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (!t) return {};
  return SmallVector<int64_t>(t.getShape());
}
static bool sameShape(Value v, ArrayRef<int64_t> s) {
  return ArrayRef<int64_t>(shape(v)) == s;
}
static bool broadcast(ArrayRef<int64_t> a, ArrayRef<int64_t> b,
                      SmallVectorImpl<int64_t> &out) {
  size_t n = std::max(a.size(), b.size());
  out.assign(n, 1);
  for (size_t i = 0; i < n; ++i) {
    auto x = i < a.size() ? a[a.size() - i - 1] : 1;
    auto y = i < b.size() ? b[b.size() - i - 1] : 1;
    if (x != y && x != 1 && y != 1) return false;
    out[n - i - 1] = std::max(x, y);
  }
  return true;
}
static LogicalResult verifyTensorOperation(Operation *op) {
  if (failed(checkID(op))) return failure();
  for (NamedAttribute attr : op->getAttrs()) {
    StringRef key = attr.getName().getValue();
    if (key != "id" && !(reduction(op) && (key == "axis" || key == "keepdim")) &&
        !(isa<RMSNormOp>(op) && key == "eps"))
      return op->emitOpError("unsupported computation attribute: ") << key;
  }
  Type result = op->getResult(0).getType();
  if (!validTensor(result))
    return op->emitOpError("requires positive static rank-1..4 f16/bf16/f32 tensors");
  auto rt = cast<RankedTensorType>(result);
  unsigned tensorCount = 0;
  for (Value v : op->getOperands()) {
    if (isa<TensorType>(v.getType())) {
      if (!validTensor(v.getType()) ||
          cast<RankedTensorType>(v.getType()).getElementType() != rt.getElementType())
        return op->emitOpError("tensor dtype/shape mismatch");
      ++tensorCount;
    } else {
      // Weak scalars must originate at a verified constant, including a fusion argument.
      Value source = v;
      if (auto a = dyn_cast<BlockArgument>(source)) {
        if (auto fusion = dyn_cast_or_null<FusionOp>(a.getOwner()->getParentOp())) {
          if (a.getArgNumber() >= fusion.getNumOperands())
            return op->emitOpError("fusion scalar argument has no operand");
          source = fusion->getOperand(a.getArgNumber());
        }
      }
      if (!source.getDefiningOp<ConstantOp>() ||
          !(v.getType().isF64() || v.getType().isSignlessInteger(64)))
        return op->emitOpError("weak scalar operands must be tcg.constant f64/i64");
    }
  }
  if (!tensorCount) return op->emitOpError("requires a tensor operand");
  if (isa<MatmulOp>(op)) {
    if (tensorCount != 2 || rt.getRank() != 2 || rt.getElementType().isF32())
      return op->emitOpError("matmul requires two rank-2 f16/bf16 tensors; f32 is unsupported");
    auto a = cast<RankedTensorType>(op->getOperand(0).getType());
    auto b = cast<RankedTensorType>(op->getOperand(1).getType());
    if (a.getRank() != 2 || b.getRank() != 2 ||
        a.getDimSize(1) != b.getDimSize(0) ||
        rt.getDimSize(0) != a.getDimSize(0) || rt.getDimSize(1) != b.getDimSize(1))
      return op->emitOpError("incompatible matmul shapes");
  } else if (isa<RMSNormOp>(op)) {
    if (tensorCount != 2 || op->getOperand(0).getType() != result)
      return op->emitOpError("rms_norm requires tensor input/weight and matching output type");
    auto x = cast<RankedTensorType>(op->getOperand(0).getType());
    auto w = cast<RankedTensorType>(op->getOperand(1).getType());
    auto eps = op->getAttrOfType<FloatAttr>("eps");
    if (w.getRank() != 1 || w.getDimSize(0) != x.getDimSize(x.getRank() - 1))
      return op->emitOpError("rms_norm weight must be one-dimensional and match the final input dimension");
    if (!eps || !eps.getType().isF64() || !std::isfinite(eps.getValueAsDouble()) || eps.getValueAsDouble() <= 0)
      return op->emitOpError("rms_norm eps must be explicit finite positive f64");
  } else if (reduction(op)) {
    if (tensorCount != 1) return op->emitOpError("reduction requires a tensor");
    auto axis = op->getAttrOfType<IntegerAttr>("axis");
    auto keep = op->getAttrOfType<BoolAttr>("keepdim");
    if (!axis || !axis.getType().isSignlessInteger(64) || axis.getInt() != -1 || !keep || !keep.getValue())
      return op->emitOpError("only axis=-1:i64, keepdim=true reduction is supported");
    auto expected = shape(op->getOperand(0));
    expected.back() = 1;
    if (!sameShape(op->getResult(0), expected))
      return op->emitOpError("reduction result must preserve rank and set final dimension to one");
  } else if (op->getNumOperands() == 1) {
    if (tensorCount != 1 || op->getOperand(0).getType() != result)
      return op->emitOpError("unary result must match tensor operand");
  } else {
    SmallVector<int64_t> expected;
    if (!broadcast(shape(op->getOperand(0)), shape(op->getOperand(1)), expected) ||
        !sameShape(op->getResult(0), expected))
      return op->emitOpError("incompatible broadcast or incorrect result shape");
  }
  return success();
}
#define VERIFY_TENSOR(OP) LogicalResult OP::verify() { return verifyTensorOperation(getOperation()); }
VERIFY_TENSOR(AddOp)
VERIFY_TENSOR(SubOp)
VERIFY_TENSOR(MulOp)
VERIFY_TENSOR(DivOp)
VERIFY_TENSOR(MatmulOp)
VERIFY_TENSOR(NegOp)
VERIFY_TENSOR(ReluOp)
VERIFY_TENSOR(ExpOp)
VERIFY_TENSOR(SiluOp)
VERIFY_TENSOR(RMSNormOp)
VERIFY_TENSOR(SumOp)
VERIFY_TENSOR(AmaxOp)
#undef VERIFY_TENSOR

LogicalResult ConstantOp::verify() {
  if (failed(checkID(getOperation()))) return failure();
  for (NamedAttribute attr : (*this)->getAttrs())
    if (attr.getName().getValue() != "id" && attr.getName().getValue() != "value")
      return emitOpError("unsupported constant attribute");
  Type t = getResult().getType();
  auto value = (*this)->getAttr("value");
  if (t.isF64()) {
    auto f = dyn_cast_or_null<FloatAttr>(value);
    if (!f || !f.getType().isF64() || !std::isfinite(f.getValueAsDouble()))
      return emitOpError("requires a finite f64 value");
  } else if (t.isSignlessInteger(64)) {
    auto i = dyn_cast_or_null<IntegerAttr>(value);
    if (!i || !i.getType().isSignlessInteger(64))
      return emitOpError("requires an i64 value");
  } else return emitOpError("constant result must be f64 or i64");
  return success();
}
LogicalResult YieldOp::verify() {
  if (!(*this)->getAttrs().empty()) return emitOpError("yield does not accept attributes");
  auto p = dyn_cast_or_null<FusionOp>((*this)->getParentOp());
  if (!p) return emitOpError("must terminate a tcg.fusion region");
  if (getNumOperands() != p.getNumResults()) return emitOpError("fusion result count mismatch");
  std::set<Value, ValueLess> unique;
  for (auto [v, r] : llvm::zip(getOperands(), p.getResults())) {
    if (v.getType() != r.getType() || !validTensor(v.getType()) ||
        !v.getDefiningOp() || v.getDefiningOp()->getParentOp() != p ||
        !tensorOp(v.getDefiningOp()) || !unique.insert(v).second)
      return emitOpError("fusion must yield unique internal tensor results with matching types");
  }
  return success();
}
LogicalResult FusionOp::verify() {
  for (NamedAttribute attr : (*this)->getAttrs())
    if (attr.getName().getValue() != "kind" && attr.getName().getValue() != "domain_shape")
      return emitOpError("unsupported fusion attribute");
  auto kind = (*this)->getAttrOfType<StringAttr>("kind");
  auto domain = (*this)->getAttrOfType<DenseI64ArrayAttr>("domain_shape");
  if (!kind || !domain || domain.empty() || domain.size() > 4 ||
      llvm::any_of(domain.asArrayRef(), [](int64_t n) { return n <= 0; }))
    return emitOpError("requires kind and positive rank-1..4 domain_shape");
  if (kind.getValue() != "pointwise" && kind.getValue() != "row" && kind.getValue() != "matmul")
    return emitOpError("unsupported fusion kind");
  Region &region = getBody();
  if (!llvm::hasSingleElement(region)) return emitOpError("requires one block");
  Block &block = region.front();
  if (block.getNumArguments() != getNumOperands() || block.empty() ||
      !isa<YieldOp>(block.back()) || getNumResults() == 0)
    return emitOpError("invalid block arguments, terminator or result count");
  for (auto [arg, operand] : llvm::zip(block.getArguments(), getOperands()))
    if (arg.getType() != operand.getType()) return emitOpError("block argument type mismatch");
  unsigned reductions = 0, matmuls = 0, computations = 0;
  std::set<Value, ValueLess> matmulDerived;
  SmallVector<int64_t> reduced(domain.asArrayRef());
  reduced.back() = 1;
  for (Operation &op : block.without_terminator()) {
    if (!tensorOp(&op) || isa<RMSNormOp>(op)) return emitOpError("body must contain only fusible original tensor computations; rms_norm must remain standalone");
    ++computations;
    if (kind.getValue() == "matmul") {
      if (isa<MatmulOp>(op)) {
        if (computations != 1) return emitOpError("matmul must start its epilogue region");
      } else if (!pointwise(&op) ||
                 !llvm::any_of(op.getOperands(), [&](Value v) { return matmulDerived.count(v); })) {
        return emitOpError("epilogue must depend on the matmul result");
      }
      matmulDerived.insert(op.getResult(0));
    }
    for (Value v : op.getOperands())
      if (v.getParentBlock() != &block) return emitOpError("implicit region capture is forbidden");
    if (isa<MatmulOp>(op)) {
      ++matmuls;
      if (kind.getValue() != "matmul" || !sameShape(op.getResult(0), domain.asArrayRef()))
        return emitOpError("matmul fusion domain mismatch");
    } else if (reduction(&op)) {
      ++reductions;
      if (kind.getValue() != "row" || !sameShape(op.getOperand(0), domain.asArrayRef()))
        return emitOpError("row reduction input must match full domain");
    }
    if (!sameShape(op.getResult(0), domain.asArrayRef()) &&
        !(kind.getValue() == "row" && sameShape(op.getResult(0), reduced)))
      return emitOpError("computation result is outside fusion domain");
  }
  if (!computations || (kind.getValue() == "row" && !reductions) ||
      (kind.getValue() == "matmul" && matmuls != 1) ||
      (kind.getValue() == "pointwise" && (matmuls || reductions)))
    return emitOpError("fusion computation kind mismatch");
  // A matmul epilogue cannot consume the GEMM result as another GEMM operand.
  return success();
}

static LogicalResult verifyGraph(ModuleOp module) {
  auto functions = module.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(functions) || !llvm::hasSingleElement(module.getBody()->getOperations()))
    return module.emitError("expected a single func.func @main");
  auto f = *functions.begin();
  if (f.getName() != "main" || f.isExternal() || !llvm::hasSingleElement(f.getBody()) || !f.getNumArguments())
    return f.emitError("requires a nonempty single-block @main");
  // Missing schema denotes legacy schema 1; schema 2 is emitted explicitly.
  auto schema = f->getAttrOfType<IntegerAttr>("tcg.schema_version");
  if (f->hasAttr("tcg.schema_version") && (!schema || !schema.getType().isSignlessInteger(64) ||
      (schema.getInt() != 1 && schema.getInt() != 2)))
    return f.emitError("unsupported tcg.schema_version; expected 1 or 2:i64");
  int64_t schemaVersion = schema ? schema.getInt() : 1;
  auto outputKind = f->getAttrOfType<StringAttr>("tcg.output_kind");
  if (!outputKind || (outputKind.getValue() != "tensor" && outputKind.getValue() != "tuple"))
    return f.emitError("requires tcg.output_kind tensor or tuple");
  auto ret = dyn_cast<func::ReturnOp>(f.getBody().front().getTerminator());
  if (!ret || ret.getNumOperands() == 0 ||
      (outputKind.getValue() == "tensor" && ret.getNumOperands() != 1))
    return f.emitError("invalid tensor/tuple return");
  std::set<std::string> ids;
  Type dtype;
  std::string device;
  for (unsigned i = 0; i < f.getNumArguments(); ++i) {
    auto a = f.getArgument(i);
    auto argAttrs = f.getArgAttrDict(i);
    if (!argAttrs) return f.emitError("input attributes are required");
    for (NamedAttribute attr : argAttrs) {
      StringRef key = attr.getName().getValue();
      if (key != "tcg.id" && key != "tcg.strides" && key != "tcg.device")
        return f.emitError("unsupported input attribute: ") << key;
    }
    auto id = f.getArgAttrOfType<StringAttr>(i, "tcg.id");
    auto strides = f.getArgAttrOfType<DenseI64ArrayAttr>(i, "tcg.strides");
    auto dev = f.getArgAttrOfType<StringAttr>(i, "tcg.device");
    if (!validTensor(a.getType()) || !id || !validID(id.getValue()) || !ids.insert(id.getValue().str()).second ||
        !strides || strides.size() != shape(a).size() ||
        llvm::any_of(strides.asArrayRef(), [](int64_t x) { return x < 0; }) ||
        !dev || !std::regex_match(dev.getValue().str(), std::regex("cuda:[0-9]+")))
      return f.emitError("invalid input tensor/id/strides/CUDA device");
    Type e = cast<RankedTensorType>(a.getType()).getElementType();
    if ((dtype && dtype != e) || (!device.empty() && device != dev.getValue()))
      return f.emitError("mixed tensor dtypes/devices are unsupported");
    dtype = e;
    device = dev.getValue().str();
  }
  bool invalid = false;
  f.walk([&](Operation *op) {
    if (op == f.getOperation() || isa<func::ReturnOp, FusionOp, YieldOp>(op)) return;
    if (schemaVersion == 1 && isa<SiluOp, RMSNormOp>(op)) {
      op->emitError("schema 1 forbids silu/rms_norm"); invalid = true;
    }
    if (!tensorOp(op) && !isa<ConstantOp>(op)) {
      op->emitError("unsupported operation in TensorGraph"); invalid = true; return;
    }
    auto id = op->getAttrOfType<StringAttr>("id");
    if (!id || !ids.insert(id.getValue().str()).second) {
      op->emitError("duplicate/missing graph id"); invalid = true;
    }
    for (Value result : op->getResults())
      if (auto t = dyn_cast<RankedTensorType>(result.getType()))
        if (t.getElementType() != dtype) {
          op->emitError("mixed graph tensor dtype"); invalid = true;
        }
  });
  for (Value v : ret.getOperands())
    if (!validTensor(v.getType())) {
      ret.emitError("only tensor returns are supported"); invalid = true;
    }
  return failure(invalid);
}

// Only recognized pure operations are deletable; unknown side effects never disappear.
struct DCEPass : PassWrapper<DCEPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DCEPass)
  StringRef getArgument() const final { return "tcg-dce"; }
  StringRef getDescription() const final { return "Delete unused recognized pure TensorGraph operations"; }
  void runOnOperation() override {
    bool changed;
    do {
      changed = false;
      SmallVector<Operation *> dead;
      getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
        if ((tensorOp(op) || isa<ConstantOp, FusionOp>(op)) && op->use_empty() && isMemoryEffectFree(op))
          dead.push_back(op);
      });
      // Erasing an outer fusion must not invalidate a separately queued child.
      std::set<Operation *> deadSet(dead.begin(), dead.end());
      SmallVector<Operation *> roots;
      for (Operation *op : dead) {
        bool ancestorDead = false;
        for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
          if (deadSet.count(p)) { ancestorDead = true; break; }
        if (!ancestorDead) roots.push_back(op);
      }
      for (Operation *op : llvm::reverse(roots)) { op->erase(); changed = true; }
    } while (changed);
  }
};

// Region construction preserves each original op/ID and all externally observed values.
// Insertion at the last selected op is safe only if every external user follows it.
static bool buildFusion(ArrayRef<Operation *> ordered, StringRef kind,
                        ArrayRef<int64_t> domain) {
  if (ordered.size() < 2) return false;
  std::set<Operation *> selected(ordered.begin(), ordered.end());
  Operation *last = ordered.back();
  SmallVector<Value> inputs, outputs;
  std::set<Value, ValueLess> inputSet, outputSet;
  for (Operation *op : ordered) {
    for (Value operand : op->getOperands())
      if (!selected.count(operand.getDefiningOp()) && inputSet.insert(operand).second)
        inputs.push_back(operand);
    for (Value result : op->getResults())
      for (Operation *user : result.getUsers()) {
        if (selected.count(user)) continue;
        if (user->getBlock() != last->getBlock() ||
            (user != last && !last->isBeforeInBlock(user))) return false;
        if (outputSet.insert(result).second) outputs.push_back(result);
      }
  }
  if (outputs.empty()) return false;
  for (Value v : inputs)
    if (Operation *def = v.getDefiningOp())
      if (def->getBlock() != last->getBlock() || !def->isBeforeInBlock(last)) return false;
  OpBuilder b(last);
  OperationState state(last->getLoc(), FusionOp::getOperationName());
  state.addOperands(inputs);
  for (Value v : outputs) state.addTypes(v.getType());
  state.addAttribute("kind", b.getStringAttr(kind));
  state.addAttribute("domain_shape", b.getDenseI64ArrayAttr(domain));
  state.addRegion();
  auto fusion = cast<FusionOp>(b.create(state));
  Block *body = new Block();
  fusion.getBody().push_back(body);
  IRMapping mapping;
  for (Value v : inputs) mapping.map(v, body->addArgument(v.getType(), fusion.getLoc()));
  b.setInsertionPointToEnd(body);
  for (Operation *op : ordered) b.clone(*op, mapping);
  OperationState yield(fusion.getLoc(), YieldOp::getOperationName());
  for (Value v : outputs) yield.addOperands(mapping.lookup(v));
  b.create(yield);
  for (auto [oldValue, newValue] : llvm::zip(outputs, fusion.getResults()))
    oldValue.replaceUsesWithIf(newValue, [&](OpOperand &use) { return !selected.count(use.getOwner()); });
  for (Operation *op : llvm::reverse(ordered)) op->erase();
  return true;
}

static SmallVector<Operation *> connected(Operation *seed,
                                         const std::function<bool(Operation *)> &accept) {
  std::set<Operation *> seen;
  SmallVector<Operation *> pending{seed};
  while (!pending.empty()) {
    Operation *op = pending.pop_back_val();
    if (!op || op->getBlock() != seed->getBlock() || !accept(op) || !seen.insert(op).second) continue;
    for (Value v : op->getOperands()) pending.push_back(v.getDefiningOp());
    for (Operation *u : op->getUsers()) pending.push_back(u);
  }
  SmallVector<Operation *> ordered;
  for (Operation &op : *seed->getBlock()) if (seen.count(&op)) ordered.push_back(&op);
  return ordered;
}

// Matmul fusion grows forward only: input pre-processing stays outside the GEMM.
static void fuseMatmuls(func::FuncOp f) {
  SmallVector<Operation *> seeds;
  for (Operation &op : f.getBody().front()) if (isa<MatmulOp>(op)) seeds.push_back(&op);
  for (Operation *seed : seeds) {
    auto domain = shape(seed->getResult(0));
    std::set<Operation *> selected{seed};
    bool changed;
    do {
      changed = false;
      for (Operation &candidate : f.getBody().front()) {
        if (!pointwise(&candidate) || selected.count(&candidate) || !sameShape(candidate.getResult(0), domain)) continue;
        bool consumes = false;
        for (Value v : candidate.getOperands())
          consumes |= selected.count(v.getDefiningOp()) != 0;
        if (consumes) { selected.insert(&candidate); changed = true; }
      }
    } while (changed);
    SmallVector<Operation *> ordered;
    for (Operation &op : f.getBody().front()) if (selected.count(&op)) ordered.push_back(&op);
    buildFusion(ordered, "matmul", domain);
  }
}
static void fuseRows(func::FuncOp f) {
  // Retry from the current block after each rewrite: no dangling candidate pointers.
  bool changed;
  do {
    changed = false;
    for (Operation &op : f.getBody().front()) {
      if (!reduction(&op)) continue;
      auto domain = shape(op.getOperand(0));
      auto reduced = domain; reduced.back() = 1;
      auto ordered = connected(&op, [&](Operation *candidate) {
        if (reduction(candidate)) return sameShape(candidate->getOperand(0), domain);
        return pointwise(candidate) && (sameShape(candidate->getResult(0), domain) || sameShape(candidate->getResult(0), reduced));
      });
      if (buildFusion(ordered, "row", domain)) { changed = true; break; }
    }
  } while (changed);
}
static void fusePointwise(func::FuncOp f) {
  bool changed;
  do {
    changed = false;
    for (Operation &op : f.getBody().front()) {
      if (!pointwise(&op)) continue;
      auto domain = shape(op.getResult(0));
      auto ordered = connected(&op, [&](Operation *candidate) {
        return pointwise(candidate) && sameShape(candidate->getResult(0), domain);
      });
      if (buildFusion(ordered, "pointwise", domain)) { changed = true; break; }
    }
  } while (changed);
}

template <unsigned Kind>
struct FusionPass : PassWrapper<FusionPass<Kind>, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FusionPass<Kind>)
  StringRef getArgument() const final {
    if constexpr (Kind == 0) return "tcg-matmul-fusion";
    if constexpr (Kind == 1) return "tcg-row-fusion";
    return "tcg-pointwise-fusion";
  }
  StringRef getDescription() const final { return "Construct verified TensorGraph fusion regions"; }
  void runOnOperation() override {
    if constexpr (Kind == 0) fuseMatmuls(this->getOperation());
    else if constexpr (Kind == 1) fuseRows(this->getOperation());
    else fusePointwise(this->getOperation());
  }
};

static llvm::json::Array jsonShape(ArrayRef<int64_t> values) {
  llvm::json::Array out;
  for (int64_t v : values) out.push_back(v);
  return out;
}
static std::string dtype(Type type) {
  if (auto t = dyn_cast<RankedTensorType>(type)) type = t.getElementType();
  if (type.isF16()) return "float16";
  if (type.isBF16()) return "bfloat16";
  if (type.isF32()) return "float32";
  if (type.isF64()) return "float64";
  return "int64";
}
static std::string scalarString(Attribute attr) {
  if (auto f = dyn_cast<FloatAttr>(attr)) {
    if (f.getValue().isZero()) return f.getValue().isNegative() ? "-0.0" : "0.0";
    llvm::SmallString<32> s;
    f.getValue().toString(s);
    return s.str().str();
  }
  return std::to_string(cast<IntegerAttr>(attr).getInt());
}

struct Exporter {
  std::map<Value, std::string, ValueLess> ids;
  llvm::json::Array nodes, units;
  unsigned nextUnit = 0;
  std::string id(Value v) { return ids.at(v); }
  void emitNode(Operation *op) {
    std::string nodeID = op->getAttrOfType<StringAttr>("id").getValue().str();
    ids[op->getResult(0)] = nodeID;
    llvm::json::Array inputs;
    for (Value v : op->getOperands()) inputs.push_back(id(v));
    llvm::json::Object attrs;
    bool scalar = isa<ConstantOp>(op);
    if (scalar) {
      attrs["scalar_kind"] = op->getResult(0).getType().isF64() ? "float" : "int";
      attrs["value"] = scalarString(op->getAttr("value"));
    } else if (isa<RMSNormOp>(op)) {
      attrs["eps"] = op->getAttrOfType<FloatAttr>("eps").getValueAsDouble();
    } else if (reduction(op)) {
      attrs["axis"] = int64_t(-1);
      attrs["keepdim"] = true;
    }
    llvm::json::Object n{{"id", nodeID}, {"op", name(op)}, {"inputs", std::move(inputs)},
                         {"shape", jsonShape(shape(op->getResult(0)))},
                         {"dtype", dtype(op->getResult(0).getType())}, {"attrs", std::move(attrs)}};
    if (scalar) n["scalar"] = true;
    nodes.push_back(std::move(n));
  }
  void emitUnit(Operation *op) {
    llvm::json::Array inputs, outputs, contents;
    std::string kind;
    SmallVector<int64_t> domain;
    if (auto fusion = dyn_cast<FusionOp>(op)) {
      kind = fusion->getAttrOfType<StringAttr>("kind").getValue().str();
      domain = SmallVector<int64_t>(fusion->getAttrOfType<DenseI64ArrayAttr>("domain_shape").asArrayRef());
      for (auto [arg, operand] : llvm::zip(fusion.getBody().front().getArguments(), fusion.getOperands())) {
        ids[arg] = id(operand);
        inputs.push_back(id(operand));
      }
      for (Operation &inner : fusion.getBody().front().without_terminator()) {
        emitNode(&inner);
        contents.push_back(id(inner.getResult(0)));
      }
      auto yield = cast<YieldOp>(fusion.getBody().front().back());
      for (auto [r, v] : llvm::zip(fusion.getResults(), yield.getOperands())) {
        ids[r] = id(v);
        outputs.push_back(id(v));
      }
    } else {
      emitNode(op);
      kind = isa<RMSNormOp>(op) ? "rms_norm" : isa<MatmulOp>(op) ? "matmul" : reduction(op) ? "row" : "pointwise";
      domain = reduction(op) ? shape(op->getOperand(0)) : shape(op->getResult(0));
      std::set<std::string> unique;
      for (Value v : op->getOperands()) if (unique.insert(id(v)).second) inputs.push_back(id(v));
      outputs.push_back(id(op->getResult(0)));
      contents.push_back(id(op->getResult(0)));
    }
    units.push_back(llvm::json::Object{{"id", "u" + std::to_string(nextUnit++)}, {"kind", kind},
                                     {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)},
                                     {"nodes", std::move(contents)}, {"domain_shape", jsonShape(domain)}});
  }
  llvm::json::Object run(ModuleOp module) {
    auto f = *module.getOps<func::FuncOp>().begin();
    llvm::json::Array inputs, outputs;
    for (unsigned i = 0; i < f.getNumArguments(); ++i) {
      std::string argID = f.getArgAttrOfType<StringAttr>(i, "tcg.id").getValue().str();
      ids[f.getArgument(i)] = argID;
      inputs.push_back(llvm::json::Object{{"id", argID}, {"shape", jsonShape(shape(f.getArgument(i)))},
          {"dtype", dtype(f.getArgument(i).getType())},
          {"strides", jsonShape(f.getArgAttrOfType<DenseI64ArrayAttr>(i, "tcg.strides").asArrayRef())},
          {"device", f.getArgAttrOfType<StringAttr>(i, "tcg.device").getValue().str()}, {"requires_grad", false}});
    }
    for (Operation &op : f.getBody().front()) {
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        for (Value v : ret.getOperands()) outputs.push_back(id(v));
      } else if (isa<ConstantOp>(op)) emitNode(&op);
      else emitUnit(&op);
    }
    auto schema = f->getAttrOfType<IntegerAttr>("tcg.schema_version");
    return llvm::json::Object{{"schema_version", schema ? schema.getInt() : int64_t(1)}, {"name", "main"},
        {"inputs", std::move(inputs)}, {"nodes", std::move(nodes)}, {"outputs", std::move(outputs)},
        {"output_kind", f->getAttrOfType<StringAttr>("tcg.output_kind").getValue().str()},
        {"units", std::move(units)}};
  }
};

static bool saveIR(ModuleOp module, const std::string &path) {
  std::error_code error;
  llvm::raw_fd_ostream out(path, error);
  if (error) { llvm::errs() << "cannot write " << path << ": " << error.message() << "\n"; return false; }
  module.print(out); out << "\n";
  return true;
}
} // namespace tcg

int main(int argc, char **argv) {
  std::string input, output, jsonOutput, dumpDir, fusion = "on";
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") {
      llvm::outs() << "tcg-opt INPUT --output OUT.mlir --json-output OUT.json --dump-dir DIR --fusion on|off\n";
      return 0;
    }
    auto option = [&](const std::string &flag, std::string &value) {
      if (arg == flag && i + 1 < argc) { value = argv[++i]; return true; }
      if (arg.rfind(flag + "=", 0) == 0) { value = arg.substr(flag.size() + 1); return true; }
      return false;
    };
    if (option("--output", output) || option("--json-output", jsonOutput) ||
        option("--dump-dir", dumpDir) || option("--fusion", fusion)) continue;
    if (arg.empty() || arg[0] == '-' || !input.empty()) {
      llvm::errs() << "unknown option or extra input: " << arg << "\n"; return 2;
    }
    input = arg;
  }
  if (input.empty() || output.empty() || jsonOutput.empty() || dumpDir.empty() || (fusion != "on" && fusion != "off")) {
    llvm::errs() << "requires INPUT, --output, --json-output, --dump-dir and --fusion on|off\n"; return 2;
  }
  // Refuse accidental source/input clobbering, including symlinks and lexical aliases.
  auto canonical = [](const std::string &path) {
    llvm::SmallString<256> p;
    if (llvm::sys::fs::real_path(path, p)) {
      p = path; llvm::sys::fs::make_absolute(p); llvm::sys::path::remove_dots(p, true);
    }
    return p.str().str();
  };
  if (canonical(input) == canonical(output) || canonical(input) == canonical(jsonOutput) || canonical(output) == canonical(jsonOutput)) {
    llvm::errs() << "input and output paths must be distinct\n"; return 2;
  }
  mlir::DialectRegistry registry;
  registry.insert<tcg::TCGDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(input, &context);
  if (!module || mlir::failed(mlir::verify(*module)) || mlir::failed(tcg::verifyGraph(*module))) return 1;
  if (auto ec = llvm::sys::fs::create_directories(dumpDir)) {
    llvm::errs() << "cannot create dump directory: " << ec.message() << "\n"; return 2;
  }
  if (!tcg::saveIR(*module, dumpDir + "/00-input.mlir")) return 2;
  mlir::PassRegistration<tcg::DCEPass>();
  mlir::PassRegistration<tcg::FusionPass<0>>();
  mlir::PassRegistration<tcg::FusionPass<1>>();
  mlir::PassRegistration<tcg::FusionPass<2>>();
  auto run = [&](std::unique_ptr<mlir::Pass> pass, const std::string &stage) {
    mlir::PassManager pm(&context);
    pm.addNestedPass<mlir::func::FuncOp>(std::move(pass));
    if (mlir::failed(pm.run(*module)) || mlir::failed(tcg::verifyGraph(*module))) return false;
    return tcg::saveIR(*module, dumpDir + "/" + stage + ".mlir");
  };
  if (!run(std::make_unique<tcg::DCEPass>(), "01-dce")) return 1;
  if (fusion == "on") {
    if (!run(std::make_unique<tcg::FusionPass<0>>(), "02-matmul-fusion") ||
        !run(std::make_unique<tcg::FusionPass<1>>(), "03-row-fusion") ||
        !run(std::make_unique<tcg::FusionPass<2>>(), "04-pointwise-fusion") ||
        !run(std::make_unique<tcg::DCEPass>(), "05-dce")) return 1;
  }
  if (!tcg::saveIR(*module, output)) return 2;
  std::error_code error;
  llvm::raw_fd_ostream out(jsonOutput, error);
  if (error) { llvm::errs() << "cannot write JSON: " << error.message() << "\n"; return 2; }
  tcg::Exporter exporter;
  out << llvm::formatv("{0:2}", llvm::json::Value(exporter.run(*module))) << "\n";
  return 0;
}
