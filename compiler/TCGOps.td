include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TCG_Dialect : Dialect {
  let name = "tcg";
  let cppNamespace = "::tcg";
}
class TCG_Op<string mnemonic, list<Trait> traits = []> : Op<TCG_Dialect, mnemonic, traits>;
class TCG_Unary<string mnemonic> : TCG_Op<mnemonic, [Pure]> {
  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
class TCG_Binary<string mnemonic> : TCG_Op<mnemonic, [Pure]> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def AddOp : TCG_Binary<"add">;
def SubOp : TCG_Binary<"sub">;
def MulOp : TCG_Binary<"mul">;
def DivOp : TCG_Binary<"div">;
def MatmulOp : TCG_Binary<"matmul">;
def NegOp : TCG_Unary<"neg">;
def ReluOp : TCG_Unary<"relu">;
def ExpOp : TCG_Unary<"exp">;
def SiluOp : TCG_Unary<"silu">;
def RMSNormOp : TCG_Op<"rms_norm", [Pure]> {
  let arguments = (ins AnyType:$input, AnyType:$weight, F64Attr:$eps);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def SumOp : TCG_Unary<"sum">;
def AmaxOp : TCG_Unary<"amax">;
def ConstantOp : TCG_Op<"constant", [Pure]> {
  let arguments = (ins);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def FusionOp : TCG_Op<"fusion", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}
def YieldOp : TCG_Op<"yield", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
  let hasVerifier = 1;
}
