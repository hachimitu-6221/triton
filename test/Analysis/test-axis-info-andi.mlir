// RUN: triton-opt %s -test-print-alignment -split-input-file -verify-diagnostics=only-expected -o /dev/null

// A low-bit mask visits an AND as a modulo: the result is contiguous up to
// the operand's divisibility and up to the mask width.
tt.func @andi_low_bit_mask(%x: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 1024 : i32}) {
  %mask = arith.constant dense<1023> : tensor<1024xi32>
  // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
  %masked = arith.andi %x, %mask : tensor<1024xi32>
  tt.return
}

// -----

// The mask width is 1024, but divisible-by-256 only guarantees 256-element
// contiguous groups.
tt.func @andi_low_bit_mask_divisibility_bound(%x: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 256 : i32}) {
  %mask = arith.constant dense<1023> : tensor<1024xi32>
  // expected-remark @below {{contiguity = [256], divisibility = [256], constancy = [1], constant_value = <none>}}
  %masked = arith.andi %x, %mask : tensor<1024xi32>
  tt.return
}

// -----

// The mask is not of the form 2^k - 1; do not overstate contiguity.
tt.func @andi_non_mask(%x: tensor<1024xi32> {tt.contiguity = 1024 : i32, tt.divisibility = 1024 : i32}) {
  %mask = arith.constant dense<1535> : tensor<1024xi32>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [1], constant_value = <none>}}
  %masked = arith.andi %x, %mask : tensor<1024xi32>
  tt.return
}

// -----

// The original reproducer shape: `(pid * BLOCK + arange(0, BLOCK)) & 1023`.
tt.func @andi_make_range() {
  %range = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %mask = arith.constant dense<1023> : tensor<1024xi32>
  // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
  %masked = arith.andi %range, %mask : tensor<1024xi32>
  tt.return
}
