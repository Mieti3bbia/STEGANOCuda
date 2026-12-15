# RS analysis for grayscale images

M02 implements UC-03 / FR04 using the two-observation estimator of Fridrich,
Goljan and Du. The input is one decoded 8-bit image. The estimator has no
access to a cover image, embedding history or calibration data.

## Evidence and scope

- **P02**. [Local ACM workshop manuscript, 2001](../References/Papers/1%20-%20classical_steganalysis/02-Reliable_Detection_of_LSB%20Steganography_in_Color.pdf).
  Page 2 §2, equations (1)–(2) define variation, disjoint groups and flips.
  Page 2 §3, equation (3) and Figure 1 describe the symmetry assumption and
  mask. Page 3 §3 gives the quadratic, root rule and conversion. Section 3.1
  discusses accuracy. The separate §4 experiment uses a 2 × 2 mask.
- **P03**. [IEEE MultiMedia 8(4), 2001, pp. 22–28](https://doi.org/10.1109/93.959097)
  ([external text](https://staff.emu.edu.tr/alexanderchefranov/Documents/CMSE492/Fridrich%20Steganalysis%202001.pdf)).
  Pages 23–24 and Figure 1 describe classification and the RS diagram.
  Page 25 confirms the two assumptions, polynomial, smaller-magnitude root
  and equation (4). We use the uncorrected estimator. The bias correction
  in equation (5) would require an independent initial bias estimate.

## Sampling and integer counts

The baseline combines P02's horizontal example with the Figure 1 mask
`M = [0, 1, 1, 0]`. Partition each row independently into disjoint
left-to-right groups of four. Each group starts at column `4j`.
Exclude the last `width % 4` samples of every row from RS alone.
There are `G = height × floor(width / 4)` groups per observation.
The histogram still includes every pixel. Future backends must reproduce
these same four triples of counts, including ties.

For a group `v`, let `f(v) = |v1−v0| + |v2−v1| + |v3−v2|`.
Evaluate both the observed group and a group with every LSB complemented.
In each case take that group's own variation as the baseline. Apply
`+M` and `−M` independently to the two interior samples.

| Operation | Even sample x | Odd sample x |
| --- | --- | --- |
| Identity | x | x |
| Positive flip F₁ | x + 1 | x − 1 |
| Negative flip F₋₁ | x − 1 | x + 1 |

All transformations and differences use signed integers. F₋₁ maps 0 to −1
and 255 to 256. Never clip, wrap or store these intermediate values as
bytes. Variation is bounded by 3 × 257. An increase counts as regular (R),
a decrease as singular (S), and equality as unchanged (U, called unusable
in P02). For each observation, R + S + U must equal G.

## Assumptions and estimator

The model assumes spatially scattered LSB replacement with independent,
balanced bits. At rate p bits per pixel, about p/2 of the pixels change.
The full complement provides the other observation at 1−p/2. For typical
unmodified images the two masks are expected to have similar R and S
frequencies. The model approximates the negative-mask curves by lines and
the positive ones by quadratics. It assumes that the R and S mask
intersections have a common horizontal coordinate and that the positive
R and S curves meet at a flip fraction of 1/2.

Define each d as R−S in the following table. P02 uses relative frequencies.
Multiplying the entire polynomial by the common group count G leaves its
roots unchanged, so integer count differences suffice.

| Input | +M | −M |
| --- | --- | --- |
| Observed | d0 | dm0 |
| Fully complemented | d1 | dm1 |

```text
a = 2(d1 + d0)
b = dm0 − dm1 − d1 − 3d0
c = d0 − dm0
a x² + b x + c = 0
p = x / (x − 1/2)
```

Choose the root with smaller absolute value before converting to p.
For distinct real roots use `q = −(b + copysign(sqrt(b²−4ac), b))/2`.
The smaller-magnitude root is `c/q`, avoiding subtraction of nearly equal
numbers. A linear equation with nonzero b has the single root `−c/b`.

### Project validity policy

These safeguards describe numerical identifiability. The papers give no
universal minimum image size for reliable inference.

- Fewer than two groups give `insufficient_groups`. This is a minimum
  replication rule. Even much larger samples may be unreliable.
- Above 2^50 groups report `precision_limit` to keep integer coefficients
  exact even with a 53-bit floating significand. Raw counts remain available.
- Zero a and b give `degenerate_equation`. A negative discriminant outside
  roundoff gives `no_real_root`. A repeated or unresolved root within
  `32 ε (b² + |4ac|)` gives `degenerate_root`. Two distinct roots of equal
  magnitude give `ambiguous_root`. Here ε is long double machine epsilon.
- A denominator within 32 ε of zero gives `singular_denominator`.
  A nonfinite result or rate outside [0, 1] gives `out_of_range`.
  Every unsuccessful status exports a null rate. Never clip or retry with
  the other root.
- `ok` means an algebraically admissible rate in bits per pixel. Small
  images, initial bias, noise, unusual structure or localized replacement
  can defeat the assumptions. Even an unmodified image can yield a positive
  estimate. No rate establishes the presence or absence of hidden data.

## Hand calculations for regression tests

Each entry lists baseline, positive and negative variation in that order.
The letters classify the two changes relative to the baseline.

| Group | Observed variations | Complemented variations |
| --- | --- | --- |
| [0, 0, 0, 0] | 0, 2, 2 (R,R) | 0, 2, 2 (R,R) |
| [0, 1, 1, 0] | 2, 0, 4 (S,R) | 2, 0, 4 (S,R) |
| [0, 2, 4, 6] | 6, 6, 6 (U,U) | 6, 6, 6 (U,U) |
| [0, 1, 2, 3] | 3, 3, 5 (U,R) | 5, 1, 9 (S,R) |
| [0, 0, 255, 255] | 255, 255, 259 (U,R) | 253, 257, 253 (R,U) |
| [255, 0, 0, 255] or [0, 255, 255, 0] | 510, 508, 512 (S,R) | 506, 508, 504 (R,S) |

For a 5 × 3 image with two constant zero groups followed by the last
endpoint pattern, ignore one rightmost pixel in each row. The four triples
(R,S,U) are (2,1,0), (3,0,0), (3,0,0), (2,1,0) in observed +/− then
complemented +/− order. This gives (d0,d1,dm0,dm1) = (1,3,3,1) and
`8x² − 4x − 2 = 0`. Thus x = (1−√5)/4 and p = (3−√5)/2.
Two [0,1,2,3] groups give `−4x² + 2x − 2 = 0`, with no real root.
Two [0,0,255,255] groups give `4x² − 2 = 0`, with a magnitude tie.
A 3 × 2 image has no complete groups even though it has six samples.

Require exact counts and statuses. Check finite rates to absolute tolerance
1e−12 against analytic values. These tests validate the implementation of
the formula, without establishing accuracy for a real image population.
