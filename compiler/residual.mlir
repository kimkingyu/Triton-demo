module {
  func.func @main(%a: tensor<7x33xf32> {tcg.id = "arg0", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}, %r: tensor<7x33xf32> {tcg.id = "arg1", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}, %b: tensor<33xf32> {tcg.id = "arg2", tcg.strides = array<i64: 1>, tcg.device = "cuda:0"}) -> tensor<7x33xf32> attributes {tcg.output_kind = "tensor"} {
    %v0 = "tcg.add"(%a, %r) {id = "v0"} : (tensor<7x33xf32>, tensor<7x33xf32>) -> tensor<7x33xf32>
    %v1 = "tcg.add"(%v0, %b) {id = "v1"} : (tensor<7x33xf32>, tensor<33xf32>) -> tensor<7x33xf32>
    %v2 = "tcg.relu"(%v1) {id = "v2"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
    return %v2 : tensor<7x33xf32>
  }
}
