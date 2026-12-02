## Common failure modes

Networks perform worse on data that lies outside of the training distribution, and by definition such cases are difficult to predict. When an easymode model gives poor output for your data, it may be that you are in such a case. Alternatively, it may be due to a problem with the input that is easy to fix. We very much appreciate [reports](#reporting-a-failure) of out-of-distribution failures, because they help us improve the models. On this page we show some common causes of poor output, so that you can recognise them in your own results.

### Scaling problems

The easymode models were trained for inference at specific pixel sizes. Easymode rescales tomograms automatically, and for that it relies on the pixel size in the tomogram's header being correct. Sometimes it is not: tomograms processed with IsoNet2, for example, often have an erroneous pixel size of 1.0 in the header.

The video below shows the effect of running inference at the wrong scale. The tomogram is the same in every frame; only the pixel size in its header was changed, to the value shown in the corner.

<div style="text-align: center;">
<video autoplay loop muted playsinline controls style="width:100%; max-width:427px; background:#fff; border-radius:8px;">
  <source src="../../assets/failure_modes_scaling.mp4" type="video/mp4">
  Video failed to load.
</video>
</div>
Ribosome segmentation of one tomogram with different pixel sizes written in its header. The correct value is 10 Å/px.
{: .subtitle }

??? note "What to do when the header pixel size is wrong"
    If the pixel size in the header is missing or wrong, pass the correct value with `--override-header-apix`:

    ```
    easymode segment ribosome --data volumes --override-header-apix 10.0
    ```

    Only use this flag when the header is wrong. If the header is correct, leave it out.

### Contrast inversion

Easymode was trained without contrast inversion. Tomograms should show dark features on a light background: membranes are darker than their surroundings, ribosomes are dark blobs on a lighter background, and so on. The video below shows ribosome segmentations for the same tomogram, segmented without (left) and with (right) contrast inversion; with contrast inversion, the segmentation output is completely wrong.

<div style="text-align: center;">
<video autoplay loop muted playsinline controls style="width:100%; max-width:640px; background:#fff; border-radius:8px;">
  <source src="../../assets/failure_modes_contrast.mp4" type="video/mp4">
  Video failed to load.
</video>
</div>
Left: dark features on a light background, as easymode expects. Right: inverted contrast.
{: .subtitle }

### Low contrast

Segmentation quality can suffer for tomograms with low contrast, which may be due to a low dose or a thick sample. The total dose in the training data collection varied from 60 to around 150 e⁻/Å². We have seen worse output for tomograms with a low total dose (say 60 e⁻/Å²) and a wide tilt range (say −60° to +60°), where the dose per tilt is particularly low.

??? note "A remark on dose"
    In our experience, tomograms are clearest when imaged with a relatively high dose. This is also suitable for subtomogram averaging: although it is sometimes suggested otherwise, a high dose does not prohibit high-resolution reconstruction. There is more to be said on this topic, but very briefly: the higher the dose per tilt image, the earlier in a tilt series the high-frequency image components are lost, and so the fewer tilt images contribute to a high-resolution subtomogram average. That is fine, as long as the orientation of your particles is not highly biased. In fact, we would say it is advisable to spend most of your useful dose on the lowest tilts, because that is also where the effective sample thickness is lowest.

### Different reconstruction algorithms

All training was done with tomograms reconstructed in Warp. These reconstructions involve CTF correction by phase flipping, direct Fourier inversion, and dose weighting. We trained on even/odd half splits and full tomograms, as well as on Noise2Noise, IsoNet2-like, and DeepDeWedge-like filtered volumes.

Other reconstruction methods may produce volumes that look very different from Warp's tomograms. Differences in post-processing can also move a tomogram further away from the training distribution. For example, Warp's deconvolution tends to hurt segmentation quality. AreTomo3's weighted back projection (WBP) works well with easymode, with or without CTF correction, but its SART reconstruction does not work as well. IMOD's WBP also works well with easymode. The videos below show the Warp and AreTomo3 cases.

<div style="text-align: center;">
<video autoplay loop muted playsinline controls style="width:100%; max-width:640px; background:#fff; border-radius:8px;">
  <source src="../../assets/failure_modes_recon_warp.mp4" type="video/mp4">
  Video failed to load.
</video>
</div>
Ribosome segmentation of the same tomogram, reconstructed in Warp without (left) and with (right) deconvolution.
{: .subtitle }

<div style="text-align: center;">
<video autoplay loop muted playsinline controls style="width:100%; max-width:640px; background:#fff; border-radius:8px;">
  <source src="../../assets/failure_modes_recon_aretomo.mp4" type="video/mp4">
  Video failed to load.
</video>
</div>
Ribosome segmentation of the same tomogram, reconstructed in AreTomo3. Top: WBP without (left) and with (right) CTF correction. Bottom: SART without (left) and with (right) CTF correction.
{: .subtitle }

### Wrong axis order

Easymode expects tomograms with the axis order ZYX (or ZXY; what matters is that Z comes first). Some software saves tomograms with the thickness along Y instead. Inference on such a tomogram runs without any error, but the output is completely wrong, and often consists of only zeroes.

### Reporting a failure

If a network gives poor results on your data, please send us an example tomogram with `easymode report`. Say which model failed and add a short comment describing what went wrong:

```
easymode report --tomogram volumes/my_tomogram.mrc --model ribosome --comment "Many ribosomes are missed" --contact you@example.org
```

`--contact` is optional. All data is kept confidential and is never released publicly.
