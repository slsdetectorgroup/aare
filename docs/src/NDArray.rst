NDArray
=============

.. _ndarray-hot-loops:

Indexing in hot loops
---------------------

``arr(i, j)`` reads the data pointer and the strides of the array. For most
element types the compiler keeps them in registers, and a loop that indexes
with ``(i, j)`` is as fast as one over raw pointers. For two groups of element
types it cannot, when the array or view is a function argument or a member:

- ``uint8_t`` and ``int8_t``, since a store to a character type may alias
  anything, including the array itself.
- ``long`` and ``unsigned long``, which on Linux are ``int64_t``, ``uint64_t``
  and ``size_t``, since shape and strides have that type.

The pointer and strides are then loaded again after every store and the loop
is not vectorized, which made ``a(i, j) += b(i, j)`` on ``uint8_t`` about 20
times slower in our benchmark. Take a view as a local variable before the
loop to avoid it:

.. code-block:: c++

    void add(aare::NDArray<uint8_t, 2> &a, const aare::NDArray<uint8_t, 2> &b) {
        auto av = a.view(); // local copies, kept in registers
        auto bv = b.view();
        for (ssize_t i = 0; i < av.shape(0); ++i)
            for (ssize_t j = 0; j < av.shape(1); ++j)
                av(i, j) += bv(i, j);
    }

This also applies to a function that gets its ``NDView`` arguments by value
or by reference: copy them to local variables first. The compound operators
(``a += b``, ``a *= 2``, ``a += b * c``) and the expressions (``a + b``) do
not need it. ``benchmarks/ndops_benchmark.cpp`` measures all of these.


.. doxygenclass:: aare::NDArray
   :members:
   :undoc-members: