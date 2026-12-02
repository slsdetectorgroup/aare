ClusterFinder
=============

``ClusterFinder`` combines the multithreaded clusterfinder :doc:`ClusterFinderMT` with a cluster sink. The
sink type is a template parameter and must derive from ``ClusterSink``. It automatically handles synchronization between the sink and the finder upon destruction or in special member functions. If you manually want to sync before continuing your script call ``sync`` or ``stop``.
Note ``stop`` also destroys the threads. After calling ``stop`` the cluster finder cannot be used anymore.
``aare`` provides two special cluster sinks ``ClusterVectorSink`` and ``ClusterFileSink``. ``ClusterVectorSink`` accumulates the found clusters in a ``ClusterVector``. ``ClusterFileSink`` writes
them to a binary cluster file. The respective derived ``ClusterFinder`` classes are called ``ClusterFinderFileSink`` and ``ClusterFinderVectorSink``. ``ClusterFinderVecrorSink`` provides special derived member functions 
``steal_clusters`` which returns the currently found clusters by move. ``get_clusters`` first drains the sink and the input queues completely and then returns all clusters by move. This is equivalent to calling ``sync`` first and then ``steal_clusters``. 

.. Note:: 
   Both ``steal_clusters`` or ``start_clusters`` return by move. The clusters found in subsequent frames passed to the cluster finder after having called any of the two member functions will be the only clusters left in the sink. 

**Example ClusterFinderVectorSink:**

.. code-block:: cpp

   #include "aare/ClusterFinderVectorSink"

   using ClusterType = aare::Cluster<int32_t, 3, 3>;

   aare::ClusterFinderVectorSink<ClusterType> cf({512, 1024}); 

   // read pedestal frames 
   cf.push_pedestal_frame(pd_frame); 

   // read frames and pass to cluster finder

   cf.find_clusters(frame); 

   auto clusters = cf.get_clusters(); 

**Example ClusterFinderFileSink:** 

.. code-block:: cpp

   #include "aare/ClusterFinderFileSink"

   using ClusterType = aare::Cluster<int32_t, 3, 3>;

   aare::ClusterFinderFileSink<ClusterType> cf(std::filesystem::path("path/my_clusters.clust"), {512, 1024}); 

   // read pedestal frames 
   cf.push_pedestal_frame(pd_frame); 

   // read frames and pass to cluster finder

   cf.find_clusters(frame); 

   // optionally sync or stop() 
   cf.sync(); 

If you want to write your custom cluster sink it needs to be derived from the base class ``ClusterSink``. ``ClusterSink`` is not publicly constructable. Make sure to overload the ``consume`` member function. The function basically handles what will be done with the found clusters. 
e.g. if you want to discard any cluster with a cluster energy above a certain threshold implement it in ``consume``. 

**Example Custom ClusterSink:**

The sink below only keeps clusters whose energy (sum of all pixel values) is
above a given threshold.

.. code-block:: cpp

    #include "aare/ClusterSink.hpp"
    #include "aare/ClusterVector.hpp"

    template <typename ClusterType>
    class ThresholdClusterSink
        : public aare::ClusterSink<ThresholdClusterSink<ClusterType>, ClusterType> {
        using Base = aare::ClusterSink<ThresholdClusterSink<ClusterType>, ClusterType>;
        friend Base; // Base calls consume() on the derived class

      public:
        // ThresholdClusterSink(double threshold) : m_threshold(threshold) {}
        // ~ThresholdClusterSink() { this->stop(); }

        //other public methods

      private:
        // double m_threshold;
        // other private members and methods

        // called on the consumer thread for every ClusterVector found in a frame
        void consume(aare::ClusterVector<ClusterType> &&clusters) {
            aare::ClusterVector<ClusterType> selected(clusters.size(),
                                                      clusters.frame_number());
            for (size_t i = 0; i < clusters.size(); ++i) {
                if (clusters[i].sum() > m_threshold)
                    selected.push_back(clusters[i]);
            }

            std::lock_guard<std::mutex> lock(m_clusters_mutex);
            m_clusters.push_back(std::move(selected));
        }
    };

    // the trailing arguments are forwarded to the sink constructor
    aare::ClusterFinder<ThresholdClusterSink<ClusterType>> cf(
        {400, 400}, 5.0, 2000, 3, 16, 1000, /*threshold=*/100.0);

One can also use the ``ClusterFinderMT`` and ``ClusterSink`` as separate components in ones script. Use the ``ClusterSink::collect`` function to start the cluster sink collection thread and make sure to synchronize properly using the ``ClusterFinderMT::sync``. 

``ClusterFinderMT::sync`` waits until all queued frames are processed and the sink queue is empty, i.e. every
``ClusterVector`` has been consumed by the sink. Only then are all clusters available in the sink.

**Example ClusterFinderMT with a separate ClusterVectorSink:**

.. code-block:: cpp

   #include "aare/ClusterFinderMT.hpp"
   #include "aare/ClusterVectorSink.hpp"

   using ClusterType = aare::Cluster<int32_t, 3, 3>;

   // declare the finder before the sink: the sink is then destroyed (and its
   // thread stopped) before the finder whose output queue it reads from
   aare::ClusterFinderMT<ClusterType> cf({512, 1024});
   aare::ClusterVectorSink<ClusterType> sink;

   // start the sink thread draining the finder's output queue
   sink.collect(cf.sink());

   // read pedestal frames
   cf.push_pedestal_frame(pd_frame);

   // read frames and pass to cluster finder
   cf.find_clusters(frame);

   // wait until all frames are processed and consumed by the sink
   cf.sync();

   auto clusters = sink.steal_clusters();

   // optionally stop explicitly: finder first, then the sink so that it
   // drains everything the finder flushes while stopping
   cf.stop();
   sink.stop();

API
---

ClusterFinder API 
^^^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterFinder
   :members:
   :undoc-members:

ClusterFinderVectorSink API 
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterFinderVectorSink
   :members:
   :undoc-members:

ClusterFinderFileSink API 
^^^^^^^^^^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterFinderFileSink
   :members:
   :undoc-members:

ClusterSink API
^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterSink
   :members:
   :undoc-members:

ClusterVectorSink API
^^^^^^^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterVectorSink
   :members:
   :undoc-members:


ClusterFileSink API
^^^^^^^^^^^^^^^^^^^^^^

.. doxygenclass:: aare::ClusterFileSink
   :members:
   :undoc-members: