# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Apache SINGA Python package.

Importing ``singa`` loads the SWIG C++ bindings (``singa_wrap``), enables
Python ``faulthandler`` for crash tracebacks, initializes SINGA logging, and
exposes the integer version number (``MAJOR * 1000 + MINOR * 100 + PATCH``)
as ``__version__``.

Main submodules:

* ``singa.device``: hardware device creation and query (CPU, CUDA, OpenCL).
* ``singa.tensor``: multi-dimensional ``Tensor`` objects and math operations.
* ``singa.autograd``: reverse-mode automatic differentiation and ``Operator``
  subclasses.
* ``singa.layer``: neural network ``Layer`` subclasses with lazy initialization.
* ``singa.model``: ``Model`` base class with computational graph execution and
  checkpointing.
* ``singa.opt``: optimizers (``SGD``, ``RMSProp``, ``AdaGrad``, ``Adam``,
  ``DistOpt``) and learning-rate schedulers (``DecayScheduler``).
* ``singa.initializer``: in-place parameter initialization functions.
* ``singa.sonnx``: ONNX export and import/execution support.
* ``singa.data`` and ``singa.image_tool``: image batch loading and augmentation.
* ``singa.utils``: shared utility helpers.

Example usage::

    import singa
    from singa import device
    from singa import tensor

    print(singa.__version__)
    dev = device.get_default_device()
    x = tensor.Tensor((2, 3), dev)
    x.set_value(1.0)
"""

from . import singa_wrap

import faulthandler
faulthandler.enable()

singa_wrap.InitLogging("")

__version__ = singa_wrap.SINGA_VERSION
