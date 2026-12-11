"""Volume files on disk: .mrc files and .zarr stores, both read and written through zarrfile. A .zarr
store is a single zip file, or a directory when the environment variable ZARRFILE_STORE is 'dir'.

Segmentation formats (--format), the same as in Ais:
  'mrc8'    .mrc, int8 values 0-127 (MRC mode 0). The default.
  'mrc32'   .mrc, float32 values 0.0-1.0.
  'zarr8'   .zarr store (OME-Zarr), int8 values 0-127.
  'zarr32'  .zarr store, float32 values 0.0-1.0.
"""
import os
import shutil

MRC_EXT = '.mrc'
ZARR_EXT = '.zarr'
VOLUME_EXTENSIONS = (MRC_EXT, ZARR_EXT)
SEGMENTATION_FORMATS = ('mrc8', 'mrc32', 'zarr8', 'zarr32')
_FORMAT_ALIASES = {'int8': 'mrc8', 'uint16': 'mrc8', 'float32': 'mrc32', 'zarr': 'zarr8'}


def segmentation_format(name):
    """The format for a --format value; raises ValueError for an unknown one."""
    fmt = _FORMAT_ALIASES.get(name, name)
    if fmt not in SEGMENTATION_FORMATS:
        raise ValueError(f"Unknown segmentation format '{name}' - choose one of {', '.join(SEGMENTATION_FORMATS)}.")
    return fmt


def volume_ext(data_format):
    return ZARR_EXT if segmentation_format(data_format).startswith('zarr') else MRC_EXT


def is_volume(path):
    return os.path.splitext(path.rstrip('/\\'))[-1] in VOLUME_EXTENSIONS


_ZARR_DIR_MARKERS = ('.zgroup', '.zarray', '.zattrs', 'zarr.json')


def remove_volume(path):
    """Delete a .mrc file or a .zarr store. A directory is only deleted if it is empty or a zarr
    store; anything else raises OSError, so a directory of other data is never removed."""
    if os.path.isdir(path) and not os.path.islink(path):
        entries = os.listdir(path)
        if entries and not any(m in entries for m in _ZARR_DIR_MARKERS):
            raise OSError(f"not removing {path}: it is a directory that is not a zarr store")
        shutil.rmtree(path)
    else:
        os.remove(path)


PLACEHOLDER_BYTES = 8192        # a 10x10x10 claim .mrc is ~5 kB; a real segmentation is megabytes
PLACEHOLDER_SHAPE = (10, 10, 10)


def is_placeholder(path):
    """A claim file written while a tomogram is being segmented, not a segmentation. A .mrc by its
    size; a .zarr store by its shape, because zarr skips all-zero chunks, so an empty but real
    segmentation can be smaller than a placeholder. A store whose header cannot be read is unfinished."""
    if path.endswith('.zarr') or os.path.isdir(path):
        import zarrfile
        try:
            with zarrfile.open(path, header_only=True) as m:
                return (int(m.header.nz), int(m.header.ny), int(m.header.nx)) == PLACEHOLDER_SHAPE
        except Exception:
            return True
    return os.path.getsize(path) <= PLACEHOLDER_BYTES


def volume_nbytes(path):
    """Size on disk; for a .zarr store the total of its files."""
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files)
    return os.path.getsize(path)
