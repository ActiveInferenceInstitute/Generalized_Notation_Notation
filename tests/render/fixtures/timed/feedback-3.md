## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

feedback-3

## StateSpaceBlock

u[4,type=int]
x[2,type=int]
x_next[2,type=int]
y[2,type=int]
y_next[2,type=int]
z[3,type=int]

## Connections

u>x_next
x>x_next
x>z
y>y_next
y>z
z>y_next

## TimedCategorical
{
  "action": "u",
  "choice": null,
  "domains": {
    "u": 4,
    "x": 2,
    "y": 2,
    "z": 3
  },
  "outcome": "z",
  "prior": {
    "x": [
      "2/5",
      "3/5"
    ],
    "y": [
      "3/7",
      "4/7"
    ]
  },
  "profile": "feedback-3",
  "state_order": [
    "x",
    "y"
  ],
  "storage": "first-axis-fastest",
  "tables": {
    "Bx": {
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
        },
        {
          "name": "u",
          "offset": 0,
          "role": "action",
          "size": 4
        }
      ],
      "cells": [
        "11/60",
        "49/60",
        "19/30",
        "11/30",
        "7/10",
        "3/10",
        "17/60",
        "43/60",
        "23/60",
        "37/60",
        "4/5",
        "1/5",
        "17/20",
        "3/20",
        "2/15",
        "13/15"
      ]
    },
    "By": {
      "axes": [
        {
          "name": "y",
          "offset": 1,
          "role": "latent",
          "size": 2
        },
        {
          "name": "y",
          "offset": 0,
          "role": "latent",
          "size": 2
        },
        {
          "name": "z",
          "offset": 0,
          "role": "observed",
          "size": 3
        }
      ],
      "cells": [
        "23/30",
        "7/30",
        "3/20",
        "17/20",
        "13/60",
        "47/60",
        "37/60",
        "23/60",
        "7/12",
        "5/12",
        "3/10",
        "7/10"
      ]
    },
    "Z": {
      "axes": [
        {
          "name": "z",
          "offset": 0,
          "role": "observed",
          "size": 3
        },
        {
          "name": "x",
          "offset": 0,
          "role": "latent",
          "size": 2
        },
        {
          "name": "y",
          "offset": 0,
          "role": "latent",
          "size": 2
        }
      ],
      "cells": [
        "3/10",
        "1/15",
        "19/30",
        "1/20",
        "7/60",
        "5/6",
        "2/15",
        "13/30",
        "13/30",
        "1/20",
        "1/3",
        "37/60"
      ]
    }
  },
  "trace": {
    "u": [
      3,
      0,
      2
    ],
    "z": [
      0,
      2,
      1,
      0
    ]
  },
  "utility": [
    -3,
    2,
    1
  ]
}
