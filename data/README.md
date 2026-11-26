# Input data

Place the IPCC WGI reference-region shapefile here:

```
data/IPCC-WGI-reference-regions-v4.shp   (+ .shx, .dbf, .prj, .cpg)
```

It is available from <https://github.com/IPCC-WG1/Atlas/tree/main/reference-regions>
(Iturbide et al., 2020, *Earth Syst. Sci. Data*, 12, 2959–2970). The ocean regions used are
MED, ARS, BOB, EIO, SIO, SOO, SPO, SAO, EAO, NAO, NPO and EPO (column `Acronym`).

The daily SST products are not stored in the repository; set `DATA_ROOT` in `config.py`.
