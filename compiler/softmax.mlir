module {
  func.func @main(%a: tensor<7x33xf32> {tcg.id = "arg0", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}) -> tensor<7x33xf32> attributes {tcg.output_kind = "tensor"} {
    %v0 = "tcg.amax"(%a) {id = "v0", axis = -1 : i64, keepdim = true} : (tensor<7x33xf32>) -> tensor<7x1xf32>
    %v1 = "tcg.sub"(%a, %v0) {id = "v1"} : (tensor<7x33xf32>, tensor<7x1xf32>) -> tensor<7x33xf32>
    %v2 = "tcg.exp"(%v1) {id = "v2"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
    %v3 = "tcg.sum"(%v2) {id = "v3", axis = -1 : i64, keepdim = true} : (tensor<7x33xf32>) -> tensor<7x1xf32>
    %v4 = "tcg.div"(%v2, %v3) {id = "v4"} : (tensor<7x33xf32>, tensor<7x1xf32>) -> tensor<7x33xf32>
    return %v4 : tensor<7x33xf32>
  }
}
