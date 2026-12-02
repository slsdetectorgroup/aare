AARE
==============================================

.. note :: 
    
    **Examples:**

    - `jupyter notebooks <https://github.com/slsdetectorgroup/aare-notebooks>`_
    - `cmake+install <https://github.com/slsdetectorgroup/aare-examples>`_
    - `git submodule <https://github.com/slsdetectorgroup/aare-submodule>`_




.. toctree::
    :caption: Installation
    :maxdepth: 3
    
    Installation
    Requirements
    Consume

.. toctree::
    :caption: Examples
    :maxdepth: 1

    auto_examples/index
    CppExamples

.. toctree::
    :caption: Python API
    :maxdepth: 3
    :hidden:

    pycalibration
    python/cluster/index
    python/file/index
    python/experimental/index
    python/histogram/index
    python/pedestal/index
    python/strixelremap/index
    pyFit
    pyDataSetAggregation
    


.. toctree::
    :caption: C++ API
    :maxdepth: 2
    
    algorithm
    NDArray
    NDView
    Frame
    File
    GapPixels
    MultiThreadedFileReader
    Dtype
    Cluster
    ClusterFinder
    ClusterFinderImpl
    ClusterFinderMT
    ClusterFile
    ClusterVector
    Histogram
    Interpolation
    JungfrauDataFile
    Pedestal
    FastPedestal
    RawFile
    RawSubFile
    RawMasterFile
    StateFile
    VarClusterFinder
    StrixelPixelRemapping/index
    DataSetAggregation



.. toctree::
    :caption: Developer
    :maxdepth: 3
    
    Philosophy
    Workflow
    Tests
    NumpyArrays
