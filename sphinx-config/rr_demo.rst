Rolls-Royce Engine Health Monitor
=================================

.. image:: _static/rolls-royce-logo.png
   :width: 220
   :alt: Rolls-Royce

A Rolls-Royce branded demonstration of aero-engine health monitoring and remaining
useful life (RUL) prediction, built on NASA's ProgPy. The demo tracks gas-path
degradation of individual engine units over flight cycles and predicts remaining
useful life with uncertainty bounds.

Data
----

The demo uses the NASA C-MAPSS turbofan engine degradation simulation dataset
(NASA Prognostics Center of Excellence). It is downloaded on first run and cached in
``~/.cache/rr_engine_health_monitor``. If the download is unavailable, the demo falls
back to ProgPy's dataset loader and then to a built-in synthetic fleet, so it always
runs offline.

Running the demo
----------------

.. code-block:: bash

   pip install -e '.[datadriven]'
   pip install matplotlib pandas requests streamlit

   # Command line demo - writes RR themed charts to ./rr_demo_output
   python -m rr_demo

   # Select engine units, dataset, and output directory
   python -m rr_demo --dataset FD001 --units 1 2 3 --output-dir rr_demo_output

   # Force the offline synthetic fleet (no network)
   python -m rr_demo --offline

   # Dashboard: RR header, engine selector, RUL chart
   streamlit run rr_demo/dashboard.py

Outputs
-------

* ``engine_<unit>_degradation.png`` - measured gas-path health index, filtered
  estimate, and forecast health with a 90% confidence band.
* ``engine_<unit>_rul_distribution.png`` - Monte Carlo distribution of remaining
  useful life at the inspection cycle.
* ``fleet_rul.png`` - predicted RUL per engine unit across the sampled fleet.

How it works
------------

#. A health index is fitted from C-MAPSS gas-path sensors (fan and core temperatures,
   pressures, and speeds), scaled 1.0 at engine entry into service to 0.0 at failure.
#. ``rr_demo.model.TurbofanDegradation`` is a ProgPy
   :class:`progpy.PrognosticsModel` describing accelerating wear of that health index.
#. A ProgPy :class:`progpy.state_estimators.UnscentedKalmanFilter` tracks health and
   wear rate over the observed flight cycles.
#. A ProgPy :class:`progpy.predictors.MonteCarlo` predictor propagates the state
   distribution to the end-of-life event to produce RUL with confidence bounds.

Attribution
-----------

Prognostics algorithms and models are provided by `NASA ProgPy
<https://github.com/nasa/progpy>`__; the data is the NASA PCoE C-MAPSS turbofan
degradation simulation dataset. This demonstration adds Rolls-Royce branding as a
presentation layer only; all upstream NASA licences, copyright headers, and
attribution are retained.
