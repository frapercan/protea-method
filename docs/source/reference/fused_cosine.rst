fused_cosine
============

Exact cosine searches over ``scipy.sparse`` CSR rows, and fused searches over
several representations of the same proteins. The plain cosine ranks sparse
rows such as the theme mass; the standardised cosine ranks frequency rows with
every column standardised by a population mean and standard deviation (the
five-residue words), computed from sparse products by an exact expansion; the
fused search sums the weighted exact cosines of dense, plain sparse and
standardised sparse components before the k nearest are chosen. The neighbours
and their distances are the same for every block size and worker count.

.. automodule:: protea_method.fused_cosine
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:
