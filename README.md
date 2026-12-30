# Wallpaper group classifier (Fourier domain, colour-blind)

    pip install -r requirements.txt
    python wallpaper_classifier.py photo.jpg --plot diagnostic.png

Options: `--crop X0 Y0 X1 Y1` (keep only the pattern), `--no-rectify` (flat scan or
head-on photo), `--focal` (pixels; EXIF is used if present), `--accept` (strictness).
From Python: `classify(cv2.imread(path)).group`.

## Method

1. **Remove colour.** Lab colour gradients become a boundary-strength map, saturated so
   any clear edge counts about the same whatever colours it separates.
2. **Undo camera tilt.** Search for the tilt that makes the Fourier spectrum most peaked.
3. **Find the lattice** from the autocorrelation, IFFT(|FFT|^2), then refine it on the
   Fourier coefficients.
4. **Test symmetries.** The operation x -> Wx + w holds when F(hW) = F(h) exp(2 pi i h.w).
   One inverse FFT gives the correlation for every shift w, which separates mirrors
   from glides. Each group is scored with a single origin shared by all its operations.
5. **Choose** the largest group whose weakest operation passes the threshold.

There is no trained model; three thresholds at the top of the file were set by hand.

## Generating patterns from Fourier series

`farris.py` follows Frank Farris, *Creating Symmetry* (Princeton, 2015): plane waves are
averaged over the group, and the complex value at each point picks a colour from a colour
wheel or a photograph.

    python farris.py p4g -o p4g.png
    python farris.py p31m --style tiles --seed 3
    python farris.py p6 --photo flower.jpg
    python farris.py p3 --terms "1,0:1  2,-1:0.6j  3,1:0.3"
    python farris.py all -o sheet.png

Random series that come close to a larger group are redrawn. Your own `--terms` are
symmetrised as given, with a warning if they have extra symmetry.

## Files

- `farris.py`, `test_farris.py`: Fourier-series patterns, and checks of their symmetry
- `wallpaper_classifier.py`, `wallpaper_groups.py`: classifier and group tables
- `synthetic.py`: labelled test photographs, randomly coloured
- `evaluate.py`: accuracy on freshly generated images
- `evaluate_images.py`: accuracy on image folders
- `test_groups.py`: checks the group tables against textbook facts
- `images/farris`: one Fourier-series pattern per group
- `images/synthetic`: 34 generated examples
- `images/real/tune`, `images/real/holdout`: 40 labelled images from Wikimedia Commons
  ("Wallpaper group-<group>-<n>.jpg"), some reduced in size. Not included in the
  repository. `tune` was used to set
  thresholds. Check each file's Commons page for its licence before redistributing.
  Some labels depend on colour, so they are not always the colour-blind answer.

## Licence

[CC0 1.0](LICENSE): code and generated images are dedicated to the public domain, so use
them for anything, without credit. This does not cover the Wikimedia Commons photos in
`images/real`, which keep their own licences.
