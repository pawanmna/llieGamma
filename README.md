# Low_Light_Pattern_Recognition

Phase 1: https://drive.google.com/file/d/1htC7YPrdNjVtcva0ups6SKuH-_D4Mwtp/view?usp=sharing

Phase 2: https://drive.google.com/file/d/1v6hN-xyHY4lUdISCKMjh6Tx6ZjZ76BLO/view?usp=sharing


### Requirements ###
1. Linux
2. Python (3.11.4)
3. numpy
4. opencv (4.6.0)
5. matplotlib (for `demo_enhancement.py`)


### Usage ###
you can just run through
```shell
python Run_LowLight_Image_Enhancement_Pixel_Adaptive.py 
    --input_dir=/path/to/your/dataset/dir/ \
    --output_dir=/path/to/save/results/ \
    --gamma_max=6                               # auto-tuning upper bound, defaults to 6

#python Run_LowLight.py --input_dir=/path/to/your/dataset/dir/ --output_dir=/path/to/save/results/ --gamma_max=6

```

### Enhancements ###
1. Stronger noise removal
   The pipeline now applies an auto-tuned denoising stage before enhancement. It combines Non-Local Means with an edge-preserving bilateral pass so noise is reduced without flattening image structure.
2. Automatic parameter tuning
   `gamma_max` is no longer used as a single fixed value for every image. It is treated as the upper bound for a per-image tuning step based on estimated brightness, contrast, and noise.
3. Faster processing
   The implementation now removes several Python channel loops, uses OpenCV erosion for dark-channel estimation, and downsamples only the expensive estimation branch for large images before resizing the transmission map back to full resolution.

### Citation ###
Jong Ju Jeon, Jun Young Park, Il Kyu Eom,   
Low-Light Image Enhancement Using Gamma Correction Prior in Mixed Color Spaces,   
Pattern Recognition,   
2023,   
https://doi.org/10.1016/j.patcog.2023.110001.
(https://www.sciencedirect.com/science/article/pii/S0031320323006994)

Keywords: Low-light image enhancement; Inverted image; Atmospheric light; Normalization; Transmission map; Retinex model; HSV color space; HSI color space; Gamma correction   
