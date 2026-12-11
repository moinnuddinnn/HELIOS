# HELIOS-DATA v0.2

## Sources and provenance

- CEA CO2 Baseline Database v22.0, printed pp. 14–15, Table 4 and Figure 3:
  https://cea.nic.in/api/cdm-report-version/view-pdf/en/82
  The five values in `datasets/reference/cea_v22.csv` are manually transcribed
  published national annual factors (including renewables, adjusted for transfers),
  converted from tCO2/MWh to gCO2/kWh by multiplying by 1000.
- Alibaba PAI GPU cluster trace 2020: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
  Cite Weng et al., MLaaS in the Wild, NSDI 2022. Import checks the publisher's
  archive SHA256. Job elapsed time includes possible waiting. Timestamps are shifted
  by the publisher; no calendar dates are inferred. Earliest valid completed-job
  subset is not representative of failures or the entire production trace.
- Ember India electricity data: https://ember-energy.org/data/india-electricity-data/
  Attribution: Ember, CC BY 4.0. Import preserves published units and periods.
  State generation intensity is not necessarily consumption intensity. The parser
  rejects unknown schemas rather than silently creating data.
- CSEP Electricity and Carbon Tracker: https://carbontracker.in/ — identified
  for future high-resolution integration; no data downloaded or imported here.
- Google cluster data: secondary future validation source, not imported here.

Raw archives and normalized data are kept out of Git. Import manifests record
file hashes and import time; Ember has no pinned publisher checksum here.
The trace replay uses scaled arrivals, synthetic workers and workload demand,
and a national annual CEA carbon factor. No physical energy savings are claimed.
The existing simulator and trained models are unchanged. No live city-level
carbon estimates are inferred from annual or monthly data.
