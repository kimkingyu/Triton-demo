module {
  func.func @main(%a: tensor<7x16xf16> {tcg.id = "arg0", tcg.strides = array<i64: 16, 1>, tcg.device = "cuda:0"}, %b: tensor<16x33xf16> {tcg.id = "arg1", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}, %bias: tensor<33xf16> {tcg.id = "arg2", tcg.strides = array<i64: 1>, tcg.device = "cuda:0"}) -> tensor<7x33xf16> attributes {tcg.output_kind = "tensor"} {
    %v0 = "tcg.matmul"(%a, %b) {id = "v0"} : (tensor<7x16xf16>, tensor<16x33xf16>) -> tensor<7x33xf16>
    %v1 = "tcg.add"(%v0, %bias) {id = "v1"} : (tensor<7x33xf16>, tensor<33xf16>) -> tensor<7x33xf16>
    %v2 = "tcg.relu"(%v1) {id = "v2"} : (tensor<7x33xf16>) -> tensor<7x33xf16>
    return %v2 : tensor<7x33xf16>
  }
}
