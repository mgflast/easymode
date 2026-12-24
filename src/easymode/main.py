import argparse
import easymode.core.config as cfg
from easymode.core.volumes import segmentation_format
import os
import sys


def _parse_zyx(s):
    parts = s.lower().split('x')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"tile size must be ZxYxX (e.g. 160x256x256), got {s!r}")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"tile size dimensions must be integers, got {s!r}")


def main():
    parser = argparse.ArgumentParser(description="easymode: pretrained general networks for cellular cryoET.")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    dev = os.path.exists('/lmb/home/mlast/easymode_dev')

    train_parser = subparsers.add_parser('train', description='Train an easymode network.')
    train_parser.add_argument('-t', "--title", type=str, required=True, help="Title of the model.")
    train_parser.add_argument("--data", nargs="+", required=True, help="One or more training datasets: a directory, a .tar archive, an Ais .scnt, or a glob. Each holds x_<flavour>/<id>.mrc inputs, y/<id>.mrc labels (0 = negative, 1 = positive, 2 = ignore), an optional validity/<id>.mrc mask and an optional metadata.json.")
    from easymode.segmentation.normalization import SCHEMES
    train_parser.add_argument('--normalization', type=str, default=None, choices=list(SCHEMES), help="How the training boxes were normalized: 'global' (the whole tomogram scaled once, before the boxes were cut out of it) or 'local' (every box by its own statistic). The model is tagged with this, and inference measures tomograms the same way. Default: read from the dataset's metadata.json, else global.")
    train_parser.add_argument('-o', "--output", type=str, default=None, help="Directory for checkpoints and the packaged model (default: ./{title}).")
    train_parser.add_argument('-e', "--epochs", type=int, help="Number of epochs to train for (default 200).", default=200)
    train_parser.add_argument('-b', "--batch_size", type=int, help="Batch size for training (default 8).", default=8)
    train_parser.add_argument('-ls', "--lr_start", type=float, help="Initial learning rate for the optimizer (default 5e-3).", default=5e-3)
    train_parser.add_argument('-le', "--lr_end", type=float, help="Final learning rate for the optimizer (default 5e-4).", default=5e-4)
    train_parser.add_argument('--weights', type=str, default=None, help="Path to a .h5 weights file to initialize training from.")
    train_parser.add_argument('--bce', type=float, default=1.0, help="Weight of the BCE component of the loss (default 1.0).")
    train_parser.add_argument('--dice', type=float, default=1.0, help="Weight of the dice component of the loss (default 1.0).")
    from easymode.segmentation.models import list_archs
    train_parser.add_argument('--arch', type=str, default='unet-membrain-groupnorm', choices=list_archs(), help="Network architecture. Default: unet-membrain-groupnorm.")
    def _parse_size(s):
        parts = s.lower().split('x')
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(f"--size must be ZxYxX (e.g. 96x96x96 or 64x128x128), got {s!r}")
        try:
            return tuple(int(p) for p in parts)
        except ValueError:
            raise argparse.ArgumentTypeError(f"--size dimensions must be integers, got {s!r}")
    train_parser.add_argument('--size', type=_parse_size, default=None, help="Training crop shape as ZxYxX (e.g. 96x96x96 or 64x128x128). Each dim must be divisible by the arch's stride product (32 for unet-membrain-groupnorm, 16 for unet-membrain-groupnorm-lite). Default: arch-specific cubic input size.")
    train_parser.add_argument('--apix', type=float, default=None, help="Pixel size of the training data in Angstrom. Default: read from metadata.json, else from the .mrc headers.")
    train_parser.add_argument('--cache', action='store_true', help="Keep every volume in RAM after its first read, instead of re-reading from disk every epoch. Prints the projected footprint at startup - roughly (n_samples x (n_flavours + 2)) x box size.")
    train_parser.add_argument('--aug_rot_xz_yz', type=float, default=0.2, help="Probability of a continuous rotation around the X or Y axis (default 0.2).")
    train_parser.add_argument('--aug_rot_xy', type=float, default=0.2, help="Probability of a continuous rotation around the Z axis (default 0.2).")
    train_parser.add_argument('--aug_flip', type=float, default=0.5, help="Probability of a mirror flip along a random axis (default 0.5). Set to 0.0 to respect chirality.")
    train_parser.add_argument('--aug_blur', type=float, default=0.2, help="Probability of Gaussian blurring (default 0.2).")
    train_parser.add_argument('--aug_scale', type=float, default=0.2, help="Probability of magnification jitter (default 0.2).")
    train_parser.add_argument('--aug_mixup', type=float, default=0.2, help="Probability of mixing in a negative sample (default 0.2). Requires negative samples.")
    train_parser.add_argument('--aug_contrast', type=float, default=0.5, help="Probability of contrast jitter (default 0.5).")
    train_parser.add_argument('--aug_flavourmix', type=float, default=0.67, help="Fraction of samples served as a blend of two input flavours rather than one pure flavour (default 0.67). Requires 2+ flavours.")
    train_parser.add_argument('--xla', action='store_true', help="Compile the training step with XLA. Typically 1.3-2x faster; the first steps are slow while the graph compiles.")
    train_parser.add_argument('--preview', type=int, nargs='?', const=30, default=None, metavar='N', help="Instead of training, write N augmented training samples and their labels to {output}/, as .mrc files, so that you can inspect what the network is actually fed (default 30).")

    set_params = subparsers.add_parser('set', help='Set environment variables.')
    set_params.add_argument('--cache-directory', type=str, help="Path to the directory to store and search for easymode network weights in.")
    set_params.add_argument('--aretomo3-path', type=str, help="Path to the AreTomo3 executable.")
    set_params.add_argument('--aretomo3-env', type=str, help="Command to initialize the AreTomo3 environment, e.g. 'module load aretomo/3.1.0'")

    subparsers.add_parser('list', help='List the features for which pretrained general segmentation networks are available.')

    download = subparsers.add_parser('download', help='Download models to the local cache, e.g. for use on a machine without internet access.')
    download.add_argument('features', metavar='FEATURE', nargs='*', type=str, help="Features to download, e.g. 'ribosome membrane' (see 'easymode list'). Also accepts the denoisers: n2n_direct, ddw_direct, iso_direct, tilt.")
    download.add_argument('--version', dest='variant', type=str, default=None, help="Which version of the model(s) to download. Default: each feature's default model.")
    download.add_argument('--all', action='store_true', help='Download every version of every model, plus the denoisers.')

    if dev:
        package = subparsers.add_parser('package', description='Package model and weights. Note that this is used for easymode models only; Ais models are packaged in Ais.')
        package.add_argument('-c', "--checkpoint_directory", type=str, required=True, help="Path to the checkpoint directory to package from.")
        package.add_argument('-t', "--title", type=str, default=None, help="Title of the model to package. If not provided, the name of the checkpoint directory is used.")
        package.add_argument('--apix', type=float, default=10.0, help="Pixel size of the training data in Angstrom (default: 10.0). This is used to rescale the model to the correct physical pixel size during inference.")

    if dev:
        extract_parser = subparsers.add_parser('extract', description='Extract subtomogram training data from annotated tomograms.')
        extract_parser.add_argument('-f', '--features', nargs='+', required=True, help="One or more feature names to extract, e.g. 'Mitochondrion3D NotMitochondrion3D'.")
        extract_parser.add_argument('--apix', type=float, required=True, help="Target XY pixel size in Angstrom. Z is always left at the native collection pixel size (10.0 A/px). XY binning factor is computed as apix / 10.0.")

    reconstruct = subparsers.add_parser('reconstruct', help='Reconstruct tomograms using WarpTools and AreTomo3.')
    reconstruct.add_argument('--frames', type=str, required=True, help="Directory containing raw frames.")
    reconstruct.add_argument('--mdocs', type=str, required=True, help="Directory containing mdocs.")
    reconstruct.add_argument('--apix', type=float, required=False, default=None, help="Pixel size of the frames in Angstrom. Leave empty to infer from mdoc.")
    reconstruct.add_argument('--axis', type=float, required=False, default=None, help="Orientation of the tilt axis in degrees. Leave empty to infer from mdoc (often wrong with Tomo5).")
    reconstruct.add_argument('--dose', type=float, required=False, default=None, help="Dose per frame in e-/A^2. Leave empty to infer from mdoc.")
    reconstruct.add_argument('--extension', type=str, default=None, help="File extension of the frames (default: auto).")
    reconstruct.add_argument('--tomo_apix', type=float, default=10.0, help="Pixel size of the tomogram in Angstrom (default: 10.0). Easymode networks were all trained at 10.0 A/px.")
    reconstruct.add_argument('--thickness', type=float, default=3000.0, help="Thickness of the tomogram in Angstrom (default: 3000).")
    reconstruct.add_argument('--shape', type=str, default=None, help="Frame shape (e.g. 4096x4096). If not provided, the shape is inferred from the data.")
    reconstruct.add_argument('--steps', type=str, default='11111111', help="8-character string indicating which processing steps to perform (default: '1111111'). Each character corresponds to a specific step: 1 to perform the step, 0 to skip it. The steps are: 1) Frame motion and CTF, 2) Importing tilt series, 3) Creating tilt stacks, 4) Tilt series alignment, 5) Import alignments, 6) Tilt series CTF, 7) Check handedness, 8) Reconstruct volumes.")
    reconstruct.add_argument('--no_halfmaps', dest='halfmaps', action='store_false', help="If set, do not generate half-maps during motion correction or tomogram reconstruction. This precludes most methods of denoising.")
    reconstruct.add_argument('--force_align', action='store_true', help="If set, force AreTomo3 alignment of tilt series even if alignment files are already present.")

    segment = subparsers.add_parser('segment', help='Segment data using pretrained easymode networks.')
    segment.add_argument( "features", metavar='FEATURE', nargs="*", type=str, help="One or more features to segment (e.g. 'ribosome membrane microtubule'). Use 'easymode list' to see available features. Optional when --model is used.")
    segment.add_argument("--data", nargs="+", type=str, required=True, help="One or more directories, file paths, glob patterns, or .txt files containing one tomogram path per line. Examples: 'volumes', 'volumes/035*.mrc volumes/036*.mrc', 'pom/subsets/good.txt'.")
    segment.add_argument('--tta', required=False, type=int, default=2, help="Integer between 1 and 16. For values > 1, test-time augmentation is performed by averaging the predictions of several transformed versions of the input. Higher values can yield better results but increase computation time. (default: 2)")
    segment.add_argument('--output', required=False, type=str, default="segmented", help="Directory to save the output (default: ./segmented/)")
    segment.add_argument('--overwrite', action='store_true', help='If set, overwrite existing segmentations in the output directory.')
    segment.add_argument('--tile', type=_parse_zyx, default=None, help="Inference tile size as ZxYxX (default 160x256x256). Each dim is capped at the volume size. Decrease if you run out of GPU memory.")
    segment.add_argument('--overlap', type=int, default=None, help="Overlap between neighbouring inference tiles, in voxels (default 32). Tiles stride by (tile - 2*overlap), so the overlap is reduced automatically if it is too large for the tile size.")
    segment.add_argument('--format', type=segmentation_format, default='mrc8', metavar='{mrc8,mrc32,zarr8,zarr32}', help="Output format for the segmented volumes. 'mrc8' (default): .mrc, 8-bit, values 0-127. 'mrc32': .mrc, 32-bit float, values 0.0-1.0. 'zarr8' / 'zarr32': the same in a compressed .zarr store (one zip file; a directory with ZARRFILE_STORE=dir).")
    segment.add_argument('--gpu', type=str, default=None, help="Comma-separated list of GPU ids to use (leave empty to use all available devices).")
    segment.add_argument('--override-header-apix', type=float, default=None, help="Override the pixel size stored in the .mrc header (in Angstrom). Only use this if the header value is missing or wrong - if the header is correct, do not use this flag. Set to 0.0 to disallow any scaling.")
    segment.add_argument('--model', type=str, default=None, help="Path to a local .h5 model, e.g. one you trained yourself with 'easymode train'. Its .json sidecar must sit next to it.")
    segment.add_argument('--version', dest='variant', type=str, default=None, help="Which version of the model to use, e.g. 'sv2-2.5d'. Default: the feature's default model. Run 'easymode list' to see the available versions.")
    segment.add_argument('--xla', action='store_true', help="Compile the model into optimized GPU code (XLA), as 'easymode train --xla' does. Can speed up segmentation after the first tomogram, which pays for the compilation. Like training with --xla it needs the CUDA compiler tools in your environment; if compiling fails, segmentation continues without it.")

    report = subparsers.add_parser('report', help='Help improve easymode by reporting model failures and sharing the relevant volumes. All data will be kept confidential and is never released publicly.')
    report.add_argument("--tomogram", type=str, help="Path to the .mrc file to upload")
    report.add_argument("--model", type=str, help="Model that gave unsatisfactory results (e.g. 'ribosome')")
    report.add_argument('--contact', type=str, required=False, default="", help="Your email address (optional).")
    report.add_argument('--comment', type=str, required=False, default="", help="Additional comments (optional).")

    pick = subparsers.add_parser('pick', help='Pick particles in segmented volumes.')
    pick.add_argument("feature", metavar='FEATURE', type=str, help="Feature to pick, based on segmentations.")
    pick.add_argument('--data', required=True, type=str, help="Path to directory containing input .mrc's.")
    pick.add_argument('--output', required=True, type=str, default=None, help="Directory to save output coordinate files to.")
    pick.add_argument('--threshold', required=False, type=float, default=128, help="Threshold to apply to volumes prior to finding local maxima (default 128). Regardless of the segmentation .mrc dtype, the value range is assumed to be 0-255.")
    pick.add_argument('--binning', required=False, type=int, default=2, help="Binning factor to apply before processing (faster, possibly less accurate). Default is 2.")
    pick.add_argument('--spacing', required=False, type=float, default=10.0, help="Minimum distance between particles in Angstrom.")
    pick.add_argument('--size', required=False, type=float, default=10.0, help="Minimum particle size in cubic Angstrom.")
    pick.add_argument('--no_tomostar', dest='tomostar', action='store_false',help='Include this flag in order NOT to rename tomograms in the .star files from etc_10.00Apx.mrc to etc.tomostar.')
    pick.add_argument("--filament", action='store_true', help="Trace filaments & sample coordinates at a given spacing. If not set, will pick isolated particles. See Ais docs.")
    pick.add_argument("--twist", type=float, default=0.0, help="For filament tracing: increment rlnAngleRot by this amount for each coordinate placed along the filament (default: 0.0)")
    pick.add_argument('--length', required=False, type=float, default=500.0, help="For filament tracing: minimum filament length to place picks along, in Angstrom (default 500).")
    pick.add_argument('--separate_filaments', action='store_true', help='For filament tracing: write one .star file per filament instead of one per tomogram.')
    pick.add_argument('--centroid', action='store_true', help='When picking globular particles, set this flag to sample coordinates at the centroid of each connected component instead of at the deepest point in the threshold level isosurface. Use only when individual particles are well separated!')
    pick.add_argument('--min_particles', type=int, default=0, help="Minimum number of particles per tomogram to output a .star file (default 0). If fewer particles are found, no .star file is written for that tomogram.")
    pick.add_argument('--subset', type=str, default=None, help="Path to a .txt file listing tomogram names (one per line), e.g. a Pom subset file. Only segmented volumes matching these tomograms will be picked.")

    denoise = subparsers.add_parser('denoise', help='Denoise or enhance contrast of tomograms.')
    denoise.add_argument('--data', nargs="+", type=str, required=True, help="One or more directories, file paths, glob patterns, or .txt files containing one tomogram path per line. Examples: 'volumes', 'volumes/035*.mrc volumes/036*.mrc', 'pom/subsets/good.txt'.")
    denoise.add_argument('--output', type=str, required=True, help="Directory to save denoised tomograms to.")
    denoise.add_argument('--method', type=str, choices=['n2n', 'ddw', 'iso'], default='n2n',
                         help="Denoising method (default 'n2n'). 'n2n' is the classic noise2noise model trained on even/odd half-map pairs. 'ddw' is the distilled DeepDeWedge model that also fills the missing wedge. 'iso' is the distilled IsoNet2 student (also fills the wedge).")
    denoise.add_argument('--tta', type=int, default=1, help="Test-time augmentation factor (default 1). Higher values increase computation time. Maximum is 16.")
    denoise.add_argument('--overwrite', action='store_true', help='If set, overwrite existing denoised tomograms in the output directory.')
    denoise.add_argument('--batch', type=int, default=1, help='Batch size (default 1). Volumes are processed in batches of 128x128x128 shaped tiles.')
    denoise.add_argument('--iter', type=int, default=1, help="Number of denoising iterations (default 1). Increasing may help contrast but beware of artifacts.")
    denoise.add_argument('--gpu', type=str, default=None, help="Comma-separated list of GPU ids to use (default '0').")
    denoise.add_argument('--weights', type=str, default=None, help="Path to a local denoiser .h5 instead of the published one for --method. A <stem>.json sidecar next to it may set 'normalization' (e.g. global_mad); without one the legacy whole-volume mean/std is used.")

    select_tilts = subparsers.add_parser('select_tilts', help='Automatic marking of tilt images to be excluded from tomogram reconstruction')
    select_tilts.add_argument('--tiltstack', type=str, required=False, default="warp_tiltseries/tiltstack", help="Directory containing tilt stacks OR path to a single tilt stack OR glob pattern for multiple tilt stack files.")
    select_tilts.add_argument('--tomostar', type=str, required=False, default=None, help="Directory containing Warp-style tomogram star files.")
    select_tilts.add_argument('--xml', type=str, required=False, default=None, help="Directory containing Warp-style tilt series .xml files. If provided, xmls will be updated to reflect excluded tilts.")
    select_tilts.add_argument('--output', type=str, required=False, default=None, help="Directory to save output tomogram star files.")
    select_tilts.add_argument('--tta', type=int, required=False, default=1, help="Test-time augmentation factor (default 1). Input images can be processed multiple times in different orientations and the results averaged to yield a (potentially) better result. Higher values increase computation time. Maximum is 8, default is 1.")
    select_tilts.add_argument('--gpu', type=str, default='0,', help="Comma-separated list of GPU ids to use (default '0').")
    select_tilts.add_argument('--overwrite', action='store_true', help='If set, overwrite existing .tomostar files. When processing a directory of tomostar files, a backup of these files is always created regardless of this setting.')
    select_tilts.add_argument('--extension', type=str, default='*.tomostar', help='Filetype extension of the tomogram star files. Default: *.tomostar')
    select_tilts.add_argument('--threshold', type=float, default=0.5, help='Minimum score for a tilt to be kept. Network scores tilts 0.0 to 1.0, where 0 is bad and 1 is good. Default: 0.5')

    if dev:
        tilt_train = subparsers.add_parser('tilt_train', description='Train tilt selection network.')
        tilt_train.add_argument('-e', "--epochs", type=int, help="Number of epochs to train for (default 200).", default=200)
        tilt_train.add_argument('-b', "--batch_size", type=int, help="Batch size for training (default 32).", default=32)
        tilt_train.add_argument('-ls', "--lr_start", type=float, help="Initial learning rate for the optimizer (default 5e-3).", default=1e-3)
        tilt_train.add_argument('-le', "--lr_end", type=float, help="Final learning rate for the optimizer (default 5e-5).", default=1e-5)

    if dev:
        denoise_train = subparsers.add_parser('denoise_train',
            description='Sample subtomograms and train a denoiser. Two stages: (1) walk datasets/ and write matched (x, y) box pairs to training/{method}/volumes_*/; (2) fit the n2n UNet on those boxes. The method picks which flavour pair to sample (n2n: even/odd; ddw: raw/ddw-corrected; iso: raw/isonet2-corrected).')
        denoise_train.add_argument('--method', type=str, choices=['n2n', 'ddw', 'iso', 'iso2'], required=True,
                                   help="Which (x, y) flavour pair to train on. 'n2n': (even, odd) -- classic noise2noise on half-map pairs. 'ddw': (raw, ddw) -- distillation from the per-dataset DDW2 teachers (requires volumes_ddw/). 'iso': (raw, isonet2-corrected) -- distillation from the per-dataset IsoNet2 teachers in training/isonet2/per_dataset/*/corrected/; gated by training/isonet2/qa_decisions.json if present, otherwise ALL corrected tomograms are sampled.")
        denoise_train.add_argument('--sample-only', action='store_true', help="Run only the sampling stage (write boxes to training/{method}/volumes_*/) and exit.")
        denoise_train.add_argument('--train-only',  action='store_true', help="Run only the training stage; assumes boxes already exist on disk.")
        denoise_train.add_argument('--samples-per-dataset', type=int, default=500, help="Boxes per dataset (default 500, matches DDW2 per-dataset budget).")
        denoise_train.add_argument('--box-size', type=int, default=96, help="Box edge in voxels (default 96).")
        denoise_train.add_argument('--workers', type=int, default=None, help="Sampling-stage worker processes (default: min(16, n_cpus)).")
        denoise_train.add_argument('--exclude', type=str, default='', help="Comma-separated dataset names/prefixes to skip entirely (e.g. '013_DIAT,024_TAN'). Prefix-match: '013' matches '013_DIAT'.")
        denoise_train.add_argument('-e', '--epochs', type=int, default=100)
        denoise_train.add_argument('-b', '--batch_size', type=int, default=32, help="Must be divisible by n_gpus.")
        denoise_train.add_argument('-ls', '--lr_start', type=float, default=1e-3, help="Initial LR. Default kept identical to the calibrated value.")
        denoise_train.add_argument('-le', '--lr_end',   type=float, default=1e-5, help="Final LR. Default kept identical to the calibrated value.")
        denoise_train.add_argument('--gpus', type=str, default='0,1,2,3', help="Comma-separated GPU ids for the training stage (default '0,1,2,3').")
        denoise_train.add_argument('--xla', action='store_true', help="Compile the network with XLA (as 'easymode train --xla'). The first steps are slow while the graph compiles.")

    score = subparsers.add_parser('score', help='Score the tilt-series alignment quality of tomograms (lower = better aligned).')
    score.add_argument("--data", nargs="+", type=str, required=True, help="One or more directories, file paths, glob patterns, or .txt files containing one tomogram path per line. Score the raw 10 A/px reconstructions, not denoised volumes.")
    score.add_argument('--model', type=str, default=None, help="Path to a local misalignment .h5 model. Its .json sidecar must sit next to it.")
    score.add_argument('--out', type=str, default=None, help="Output .star file. Default: the Pom summary (./pom/summary.star) if it exists, else ./alignment_scores.star. Scores are added as columns alignment_score and alignment_spread.")
    score.add_argument('--overwrite', action='store_true', help='If set, rescore tomograms that already have an alignment_score in the output.')
    score.add_argument('--gpu', type=str, default=None, help="GPU id to use (default: first available).")


    args = parser.parse_args()

    if args.command == 'train':
        from easymode.segmentation.models import get_arch
        if args.size is not None:
            crop_shape = args.size
        else:
            d = get_arch(args.arch)['input_shape'][0]
            crop_shape = (d, d, d)
        if args.preview is not None:
            from easymode.segmentation.train import preview_samples
            preview_samples(args.data, output=args.output or f'{args.title}_samples', crop_shape=crop_shape, n=args.preview)
        else:
            from easymode.segmentation.train import train_model, AugConfig
            train_model(title=args.title,
                        data=args.data,
                        output=args.output,
                        batch_size=args.batch_size,
                        epochs=args.epochs,
                        lr_start=args.lr_start,
                        lr_end=args.lr_end,
                        weights_path=args.weights,
                        bce_weight=args.bce,
                        dice_weight=args.dice,
                        arch=args.arch,
                        crop_shape=crop_shape,
                        cache=args.cache,
                        apix=args.apix,
                        normalization=SCHEMES.get(args.normalization),
                        xla=args.xla,
                        aug=AugConfig(rot_xz_yz=args.aug_rot_xz_yz,
                                      rot_xy=args.aug_rot_xy,
                                      flip=args.aug_flip,
                                      blur=args.aug_blur,
                                      scale=args.aug_scale,
                                      mixup=args.aug_mixup,
                                      contrast=args.aug_contrast,
                                      flavourmix=args.aug_flavourmix),
                        )
    elif args.command == 'denoise_train':
        from easymode.training import run as denoise_train_run
        excl = tuple(s.strip() for s in args.exclude.split(',') if s.strip())
        denoise_train_run(method=args.method,
                          sample_only=args.sample_only,
                          train_only=args.train_only,
                          samples_per_dataset=args.samples_per_dataset,
                          box_size=args.box_size,
                          workers=args.workers,
                          exclude=excl,
                          epochs=args.epochs,
                          batch_size=args.batch_size,
                          lr_start=args.lr_start,
                          lr_end=args.lr_end,
                          gpus=args.gpus,
                          xla=args.xla)
    elif args.command == 'score':
        from easymode.score.inference import dispatch as score_dispatch
        score_dispatch(data=args.data, model=args.model, out=args.out, overwrite=args.overwrite, gpu=args.gpu)
    elif args.command == 'tilt_train':
        from easymode.tiltfilter.train import train_model
        train_model(batch_size=args.batch_size,
                    epochs=args.epochs,
                    lr_start=args.lr_start,
                    lr_end=args.lr_end, )
    elif args.command == 'denoise':
        import easymode.n2n.inference as n2n
        n2n.dispatch(method=args.method,
                     input_directory=args.data,
                     output_directory=args.output,
                     tta=args.tta,
                     batch_size=args.batch,
                     overwrite=args.overwrite,
                     iter=args.iter,
                     gpus=args.gpu,
                     weights=args.weights)
    elif args.command == 'select_tilts':
            print("\033[38;5;208mthis network is experimental and probably not yet suited for general use.\033[0m")
            import easymode.tiltfilter.inference as tiltfilter
            tiltfilter.dispatch(input_tiltstack=args.tiltstack,
                                input_tomostar=args.tomostar,
                                input_xml=args.xml,
                                output_directory=args.output,
                                tta=args.tta,
                                gpus=args.gpu,
                                overwrite=args.overwrite,
                                extension=args.extension,
                                threshold=args.threshold)
    elif args.command == 'segment':
        features = [f.lower() for f in args.features]
        if args.model is not None:
            if not args.model.endswith('.h5'):
                parser.error(f'--model must point to a .h5 file, got {args.model!r}')
            if not os.path.exists(args.model):
                parser.error(f'{args.model}: no such file.')
            if not os.path.exists(os.path.splitext(args.model)[0] + '.json'):
                parser.error(f'{args.model}: missing its .json sidecar (metadata with apix, arch, normalization).')
            if not features:
                features = [os.path.splitext(os.path.basename(args.model))[0].lower()]
        elif not features:
            parser.error('name at least one feature to segment, or point at a local model with --model.')
        from easymode.core.distribution import get_engine
        from easymode.core.ais_wrapper import dispatch_segment as dispatch_segment_2d
        from easymode.segmentation.inference import dispatch_segment as dispatch_segment_3d
        failed = []
        for feature in features:
            if args.model is not None:
                mode = '3d'   # a local 2D model is a .scnm, owned by Ais
            else:
                mode = get_engine(feature, args.variant)
            if mode is None:
                print(f"No {args.variant + ' ' if args.variant else ''}model available for '{feature}' - run 'easymode list' to see what is available.")
                failed.append(feature)
                continue
            dispatch = dispatch_segment_2d if mode == '2d' else dispatch_segment_3d
            kwargs = dict(
                feature=feature,
                data_directory=args.data,
                output_directory=args.output,
                tta=args.tta,
                batch_size=1,
                overwrite=args.overwrite,
                data_format=args.format,
                gpus=args.gpu,
                data_apix=args.override_header_apix,
                variant=args.variant,
                xla=args.xla,
            )
            if mode != '2d':
                kwargs['tile_size'] = args.tile
                kwargs['overlap'] = args.overlap
                kwargs['model_path'] = args.model
            try:   # a failed feature exits non-zero, but the other features still run
                dispatch(**kwargs)
            except SystemExit as e:
                if e.code not in (0, None):
                    failed.append(feature)
        if failed:
            sys.exit(1)
    elif args.command == 'report':
        from easymode.core.reporting import report
        report(volume_path=args.tomogram,
               model=args.model,
               contact=args.contact,
               comment=args.comment)
    elif args.command == 'pick':
        from easymode.core.ais_wrapper import pick
        pick(target=args.feature,
             data_directory=args.data,
             output_directory=args.output,
             threshold=args.threshold,
             spacing=args.spacing,
             size=args.size,
             binning=args.binning,
             tomostar=args.tomostar,
             filament=args.filament,
             rotation_per_sample=args.twist,
             per_filament_star_file=args.separate_filaments,
             filament_length=args.length,
             centroid=args.centroid,
             min_particles=args.min_particles,
             subset=args.subset)
    elif args.command == 'reconstruct':
        from easymode.core.warp_wrapper import reconstruct
        reconstruct(frames=args.frames,
                    mdocs=args.mdocs,
                    apix=args.apix,
                    axis=args.axis,
                    dose=args.dose,
                    extension=args.extension,
                    tomo_apix=args.tomo_apix,
                    thickness=args.thickness,
                    shape=args.shape,
                    steps=args.steps,
                    halfmaps=args.halfmaps,
                    force_align=args.force_align)
    elif args.command == 'set':
        if args.cache_directory:
            if os.path.exists(args.cache_directory):
                cfg.edit_setting("MODEL_DIRECTORY", args.cache_directory)
                print(f'Set easymode model directory to {args.cache_directory}. From now on, networks weights will be downloaded to and searched for in this directory. You may have to move previously downloaded models to this new directory, or download them again.')
            else:
                print(f'Directory {args.cache_directory} could not be found. Reverting to the previous directory: {cfg.settings["MODEL_DIRECTORY"]}.')
        if args.aretomo3_path:
            if os.path.exists(args.aretomo3_path):
                cfg.edit_setting("ARETOMO3_PATH", args.aretomo3_path)
                print(f'Set AreTomo3 path to {args.aretomo3_path}.')
            else:
                print(f'Path {args.aretomo3_path} could not be found. Reverting to the previous path: {cfg.settings["ARETOMO3_PATH"]}.')
        if args.aretomo3_env:
            cfg.edit_setting("ARETOMO3_ENV", args.aretomo3_env)
            print(f'Set AreTomo3 environment command to {args.aretomo3_env}.')
    elif args.command == 'extract':
        from easymode.segmentation.extract import extract_training_data
        extract_training_data(features=args.features, apix=args.apix)
    elif args.command == 'package':
        from easymode.core.packaging import package_checkpoint
        package_checkpoint(title=args.checkpoint_directory.strip() if args.title is None else args.title, checkpoint_directory=args.checkpoint_directory, apix=args.apix)
    elif args.command == 'list':
        from easymode.core.distribution import list_remote_models
        list_remote_models()
    elif args.command == 'download':
        from easymode.core.distribution import download_models
        if not args.features and not args.all:
            parser.error('name at least one feature to download, or use --all.')
        download_models(args.features, version=args.variant, everything=args.all)

if __name__ == "__main__":
    main()


