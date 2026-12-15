# Worked case for check a bayes normalizer

Two joint-mass vectors can be proportional. Both give posterior masses of one quarter and three quarters, while their cue probabilities are one half and one quarter.

A cue that has zero likelihood in every prior-supported state has probability zero. Normalization must fail for that case.

```pycon
>>> from fractions import Fraction as Q
>>> prior = (Q(1, 2), Q(1, 2))
>>> def update(likelihood):
...     joint = tuple(p * l for p, l in zip(prior, likelihood, strict=True))
...     cue = sum(joint)
...     return cue, tuple(x / cue for x in joint) if cue else None
>>> a, b = update((Q(1, 4), Q(3, 4))), update((Q(1, 8), Q(3, 8)))
>>> (a[0], b[0], a[1] == b[1])
(Fraction(1, 2), Fraction(1, 4), True)
>>> update((0, 0))
(Fraction(0, 1), None)

```

This is an original, synthetic exercise. The [pinned public entry point](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e84e9d83830a208d5ce20198702f80db3361c5c1/tests/export/cascadia/smith_river_homing.geo-infer.json) supplies project context for the method. Execute a native path separately if a claim depends on that path.
