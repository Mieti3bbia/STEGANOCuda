# RS method · decision record

**Reserved for UC-03 / FR04.** No estimator, numerical test
vectors or implementation is approved here. The specification's smoothness
example is insufficient to define the complete method.

## Primary sources available

| ID | Version and access | Relevant evidence |
| --- | --- | --- |
| P02 | Fridrich, Goljan & Du, [ACM workshop manuscript](../References/Papers/1%20-%20classical_steganalysis/02-Reliable_Detection_of_LSB%20Steganography_in_Color.pdf), 2001, local full text | Page 2 §2 for grouping, transformations and categories. Pages 2–3 §3 for assumptions and estimator. Page 3 §3.1 for limitations. |
| P03 | Same authors, [IEEE MultiMedia 8(4)](https://doi.org/10.1109/93.959097), 2001, [external full text](https://staff.emu.edu.tr/alexanderchefranov/Documents/CMSE492/Fridrich%20Steganalysis%202001.pdf) | Pages 23–25 for terminology, model and estimation including equation 4. Pages 25–26 discuss accuracy and experimental choices. |

The workshop and journal versions are distinct. Their examples include
different group arrangements. Record the choice for this project explicitly.
P04 is a separate sample-pair method and requires its own approval.

## Questions to resolve before M02 implementation

1. Which source version, group geometry, traversal order and mask define the
   baseline? Which samples contribute to each count?
2. Which incomplete row or image groups are excluded, and how is the number
   of eligible groups reported for odd or tiny images?
3. How are endpoint transformations represented in signed arithmetic? How
   will the tests catch wrapping or unintended clipping?
4. Which categories, normalizations, transformed observations, assumptions
   and estimator branch apply? Distinguish units and the interpretation of
   estimated rates from observed sample changes.
5. How should the method report insufficient support, degenerate coefficients,
   ambiguous or non-real roots, invalid denominators and out-of-domain estimates?
6. Which hand-checked examples establish expected counts and validity outcomes?
   What tolerance and precision apply to host interpretation?

## Acceptance evidence to add

Cite the exact primary passages alongside the selected mathematical definition.
Record project choices separately from published assumptions. Include hand
calculations for ordinary groups, ties, extrema, odd dimensions and invalid
estimates before writing the CPU implementation. Require identical raw counts
on every backend and preserve explicit invalid or inconclusive statuses.

Analysis consumes the image alone. Ground truth stays in evaluation. If a
decision lacks evidence, keep the affected estimate pending and continue with
independent histogram and pair work when authorized.
