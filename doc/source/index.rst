.. HeavyEdge-Classify documentation master file, created by
   sphinx-quickstart on Tue Mar 17 20:23:57 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

********************************
HeavyEdge-Classify documentation
********************************

HeavyEdge-Classify is a Python package for probabilistic classification of coating edge profiles.

.. note::

   This package provides only the model architecture and command line interfaces.
   It does not include any pre-trained model or training data.

Usage
=====

HeavyEdge-Classify is designed to be used either as a command line program or as a Python module.

Command line
------------

Command line interface provides pre-defined subroutines for training and prediction.
It can be invoked by:

..
   # mod: Explain the architecture option and its current execution scope.

.. code-block:: bash

   heavyedge classify-train profiles.h5 labels.npy -o model.pkl
   heavyedge classify-train profiles.h5 labels.npy --architecture rocket -o model.pkl
   heavyedge classify-predict profiles.h5 model.pkl -o probabilities.npy

The ``--architecture`` choices are ``rocket``, ``minirocket``, and
``multirocket``. If the option is omitted, ``minirocket`` is used. The initial
tsai/PyTorch feature-extraction implementation runs on the CPU only.

Refer to help message of each command for their arguments.

Python module
-------------

The Python module :mod:`heavyedge_classify` provides functions and classes for Python runtime.
Refer to :ref:`api` section for high-level interface.

Module reference
================

.. module:: heavyedge_classify

This section provides reference for :mod:`heavyedge_classify` Python module.

.. _api:

Runtime API
-----------

.. automodule:: heavyedge_classify.api
    :members:

Low-level API
-------------

.. automodule:: heavyedge_classify.model
    :members:
