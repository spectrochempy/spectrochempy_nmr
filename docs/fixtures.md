# Example data credits

The gallery files are listed in [the fixture manifest](gallery-fixtures.toml).
Pulse-program source and generated index files are excluded.

Bruker paths in the table are relative to `nmrdata/bruker/tests/nmr/`.

| File or dataset / source | Attribution | Licence |
| --- | --- | --- |
| [TopSpin 1D — `topspin_1d/1`](https://github.com/spectrochempy/spectrochempy_data/tree/08bb9b0cbff8f4363c48b6bff7ccb743f8140e0a/testdata/nmrdata/bruker/tests/nmr/topspin_1d/1) | Christian Fernandez, LCS | [CC BY 4.0][ccby] |
| [TopSpin 2D — `topspin_2d/1`](https://github.com/spectrochempy/spectrochempy_data/tree/08bb9b0cbff8f4363c48b6bff7ccb743f8140e0a/testdata/nmrdata/bruker/tests/nmr/topspin_2d/1) | Christian Fernandez, LCS | [CC BY 4.0][ccby] |
| [CP series — `CP`](https://github.com/spectrochempy/spectrochempy_data/tree/08bb9b0cbff8f4363c48b6bff7ccb743f8140e0a/testdata/nmrdata/bruker/tests/nmr/CP) | LCS; Christian Fernandez | [CC BY 4.0][ccby] |
| [Recovery series — `relax/100`](https://github.com/spectrochempy/spectrochempy_data/tree/08bb9b0cbff8f4363c48b6bff7ccb743f8140e0a/testdata/nmrdata/bruker/tests/nmr/relax/100) | Christian Fernandez, LCS | [CC BY 4.0][ccby] |
| [PEG 600 PFG — `relax/102/ser`](https://github.com/spectrochempy/spectrochempy_data/blob/08bb9b0cbff8f4363c48b6bff7ccb743f8140e0a/testdata/nmrdata/bruker/tests/nmr/relax/102/ser) | Cassandre Kouvatas | [CC BY 4.0][ccby] |
| [PST-5 MQMAS — `MQMAS_27AL_PST5/51`](https://github.com/spectrochempy/spectrochempy_data/tree/86f8c4b9bf6dcbd512a7d8d0c476c1b2a7e1d18d/testdata/nmrdata/bruker/tests/nmr/MQMAS_27AL_PST5/51) | Christian Fernandez, LCS | [CC BY 4.0][ccby] |
| [STMAS — `RbNO3/15`](https://github.com/spectrochempy/spectrochempy_data/tree/34448ef343f17a2ee57d2bc06661ac90e2d1ff48/testdata/nmrdata/bruker/tests/nmr/RbNO3/15) | Christian Fernandez | [CC BY 4.0][ccby] |
| [Multiplex — `RbNO3/206`](https://github.com/spectrochempy/spectrochempy_data/tree/34448ef343f17a2ee57d2bc06661ac90e2d1ff48/testdata/nmrdata/bruker/tests/nmr/RbNO3/206) | Christian Fernandez | [CC BY 4.0][ccby] |
| [Multiplex — `MULTIPLEX/3` and `MULTIPLEX/4`](https://github.com/spectrochempy/spectrochempy_data/tree/34448ef343f17a2ee57d2bc06661ac90e2d1ff48/testdata/nmrdata/bruker/tests/nmr/MULTIPLEX) | Christian Fernandez | [CC BY 4.0][ccby] |
| [Alumina — `alumina_800C/12`](https://github.com/spectrochempy/spectrochempy_data/tree/34448ef343f17a2ee57d2bc06661ac90e2d1ff48/testdata/nmrdata/bruker/tests/nmr/alumina_800C/12) | Christian Fernandez | [CC BY 4.0][ccby] |
| [`nmrdata/jeol/epicatechin_1h.jdf`](https://doi.org/10.57992/nmrxiv.p33.s192) | — | [CC0 1.0][cc0] |
| [Epicatechin COSY JDF](https://doi.org/10.57992/nmrxiv.p33.s192.d875) and [JCAMP-DX](https://doi.org/10.57992/nmrxiv.p33.s192.d873) — `nmrdata/jeol/epicatechin_cosy.{jdf,jdx}` | — | [CC0 1.0][cc0] |
| [Gossypol COSY, converted RR plane](https://nmrxiv.org/sample/S213) — `nmrdata/nmrpipe/nmrpipe_2d_cosy_example.ft2` | — | [CC0 1.0][cc0] |

## Optional JEOL qualification data

| Files / source | Attribution | Licence |
| --- | --- | --- |
| [Luteolin COSY JDF and JCAMP-DX](https://doi.org/10.57992/nmrxiv.p33.s214) | — | [CC0 1.0][cc0] |
| [Epicatechin COSY pair and raw HSQC](https://doi.org/10.57992/nmrxiv.p33.s192) | — | [CC0 1.0][cc0] |
| [Rutin COSY JDF and JCAMP-DX](https://doi.org/10.57992/nmrxiv.p33.s188) | — | [CC0 1.0][cc0] |

The file hashes and expected names are in
[`test_jeol_cosy_magnitude.py`](../tests/qualification/test_jeol_cosy_magnitude.py).
Run the optional checks with:

```console
NMR_JEOL_COSY_DIR=/path/to/CENAPT python -m pytest -q tests/qualification/test_jeol_cosy_magnitude.py
```

Fixture setup and generated reader inputs are described in the
[documentation build instructions](README.md).

[ccby]: https://creativecommons.org/licenses/by/4.0/
[cc0]: https://creativecommons.org/publicdomain/zero/1.0/
