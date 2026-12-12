## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

rare-2

## ModelAnnotation

A fair static bit produces two rare reports. Exact filtering gives
[1/3, 2/3] then [1/5, 4/5]. The prefix masses are 1.5e-13 and 2.5e-26.
A backend that clips small emission probabilities to 1e-12 instead
returns [1/2, 1/2] twice and must refuse this result.

## StateSpaceBlock

r[2,type=int]
u[1,type=int]
x[2,type=int]
x_next[2,type=int]

## Connections

x>r
x>x_next

## TimedCategorical
{
  "action": "u",
  "choice": null,
  "domains": {
    "r": 2,
    "u": 1,
    "x": 2
  },
  "outcome": "r",
  "prior": {
    "x": [
      "1/2",
      "1/2"
    ]
  },
  "profile": "rare-2",
  "state_order": [
    "x"
  ],
  "storage": "first-axis-fastest",
  "tables": {
    "B": {
      "axes": [
        {
          "name": "x",
          "offset": 1,
          "role": "latent",
          "size": 2
        },
        {
          "name": "x",
          "offset": 0,
          "role": "latent",
          "size": 2
        }
      ],
      "cells": [
        1,
        0,
        0,
        1
      ]
    },
    "R": {
      "axes": [
        {
          "name": "r",
          "offset": 0,
          "role": "observed",
          "size": 2
        },
        {
          "name": "x",
          "offset": 0,
          "role": "latent",
          "size": 2
        }
      ],
      "cells": [
        "1/10000000000000",
        "9999999999999/10000000000000",
        "1/5000000000000",
        "4999999999999/5000000000000"
      ]
    }
  },
  "trace": {
    "r": [
      0,
      0
    ],
    "u": [
      0
    ]
  },
  "utility": [
    0,
    1
  ]
}
