# FRM-DETR core modules

This release contains four PyTorch module files. The demo runs each module independently on a random CPU tensor and prints its input and output shapes. Its dimensions are illustrative. Running the full detector requires integrating the custom modules into an Ultralytics model and supplying a complete model configuration.

```bash
python -m pip install -r requirements.txt
python frm_detr.py
```

- [modules/block.py](modules/block.py) implements the C2f-RMBC block.
- [modules/gcconv.py](modules/gcconv.py) implements GCConv.
- [modules/PlainUSR.py](modules/PlainUSR.py) provides RepMBConv.
- [modules/transformer.py](modules/transformer.py) implements the FogMALA encoder layer.

The C2f-RMBC and GCConv modules import their base layers from the installed Ultralytics package. Use the example YAML as a template for describing your own detection dataset. [Dataset template](dataset.example.yaml)

## Attribution

Parts of the FRM-DETR source were adapted from Ultralytics v8.0.201 under the GNU Affero General Public License v3.0. [Ultralytics v8.0.201](https://github.com/ultralytics/ultralytics/tree/v8.0.201) · [License](LICENSE)

RepMBConv is based on PlainUSR, and GCConv is based on Golden Cudgel Network. FogMALA builds on the Magnitude-Aware Linear Attention segmentation implementation. The upstream MIT and Apache 2.0 notices are included. [PlainUSR](https://github.com/icandle/PlainUSR) · [Golden Cudgel Network](https://github.com/gyyang23/GCNet) · [MALA implementation](https://github.com/qhfan/MALA/blob/main/segmentation/mmseg/models/backbones/MALA.py) · [Upstream notices](licenses)
