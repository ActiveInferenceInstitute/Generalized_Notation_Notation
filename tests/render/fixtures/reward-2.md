## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

reward-2

## ModelAnnotation

A fair static bit is observed twice without error. Both reports are zero.
The other state cannot be reached. Its large reward must never turn a
tiny numerical leak into a spurious positive utility.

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
  "profile": "reward-2",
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
        1,
        0,
        0,
        1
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
    1e+30
  ]
}
