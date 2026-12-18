// RUN: triton-opt %s -test-print-alignment -split-input-file -verify-diagnostics=only-expected -o /dev/null

// A uniform value with low bits clear, OR'd with an aligned contiguous range,
// preserves the range's contiguity.
tt.func @ori_aligned_uniform(%base: tensor<1024xi32> {tt.constancy = 1024 : i32, tt.divisibility = 1024 : i32},
                             %range: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 1024 : i32}) {
  // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
  %res = arith.ori %base, %range : tensor<1024xi32>
  tt.return
}

// -----

// The same conditions hold with the operands reversed.
tt.func @ori_aligned_uniform_commuted(%base: tensor<1024xi32> {tt.constancy = 1024 : i32, tt.divisibility = 1024 : i32},
                                       %range: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 1024 : i32}) {
  // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
  %res = arith.ori %range, %base : tensor<1024xi32>
  tt.return
}

// -----

// The uniform operand is not divisible by the range contiguity: it can carry
// into the low bits, so do not claim contiguity.
tt.func @ori_uniform_not_aligned(%base: tensor<1024xi32> {tt.constancy = 1024 : i32, tt.divisibility = 512 : i32},
                                 %range: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 1024 : i32}) {
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [1], constant_value = <none>}}
  %res = arith.ori %base, %range : tensor<1024xi32>
  tt.return
}

// -----

// The range's group starts are not aligned to its contiguity, so do not claim
// contiguity.
tt.func @ori_range_not_aligned(%base: tensor<1024xi32> {tt.constancy = 1024 : i32, tt.divisibility = 1024 : i32},
                               %range: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 512 : i32}) {
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [1], constant_value = <none>}}
  %res = arith.ori %base, %range : tensor<1024xi32>
  tt.return
}

// -----

// A uniform base divisible by the block size OR'd with an arange tile.
tt.func @ori_make_range() {
  %base = arith.constant dense<1024> : tensor<1024xi32>
  %range = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
  %res = arith.ori %base, %range : tensor<1024xi32>
  tt.return
}
