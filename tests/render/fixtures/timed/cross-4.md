## GNNSection

ActInfPOMDP

## GNNVersionAndFlags

GNN v1

## ModelName

cross-4

## StateSpaceBlock

u[4,type=int]
x[2,type=int]
x_next[2,type=int]
y[2,type=int]
y_next[2,type=int]
z[4,type=int]

## Connections

u>x_next
x>x_next
x>y_next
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
    "z": 4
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
  "profile": "cross-4",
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
          "size": 4
        },
        {
          "name": "x",
          "offset": 0,
          "role": "latent",
          "size": 2
        }
      ],
      "cells": [
        "7/10",
        "3/10",
        "1/12",
        "11/12",
        "3/20",
        "17/20",
        "11/20",
        "9/20",
        "31/60",
        "29/60",
        "7/30",
        "23/30",
        "1/3",
        "2/3",
        "49/60",
        "11/60",
        "5/6",
        "1/6",
        "13/60",
        "47/60",
        "17/60",
        "43/60",
        "41/60",
        "19/60",
        "13/20",
        "7/20",
        "11/30",
        "19/30",
        "7/15",
        "8/15",
        "19/20",
        "1/20"
      ]
    },
    "Z": {
      "axes": [
        {
          "name": "z",
          "offset": 0,
          "role": "observed",
          "size": 4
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
        "17/60",
        "1/6",
        "1/5",
        "7/20",
        "3/10",
        "11/60",
        "7/30",
        "17/60",
        "7/30",
        "1/12",
        "13/60",
        "7/15",
        "2/15",
        "1/15",
        "1/30",
        "23/30"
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
      2,
      3,
      1,
      0
    ]
  },
  "utility": [
    -3,
    2,
    1,
    5
  ]
}
