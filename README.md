![Python Version](https://img.shields.io/badge/python-3.10+-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![tests](https://github.com/danionella/daio/actions/workflows/test.yml/badge.svg)
[![PyPI - Version](https://img.shields.io/pypi/v/daio)](https://pypi.org/project/daio/)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/daio.svg)](https://anaconda.org/conda-forge/daio)
![GitHub last commit](https://img.shields.io/github/last-commit/danionella/daio)

# daio
Speed-optimized, frame-accurate video and data IO tools for Python.

Links: [API documentation](http://danionella.github.io/daio), [GitHub repository](https://github.com/danionella/daio)

## Features

#### Video IO
- **Efficient Video Reading**: Use `VideoReader` for fast frame-accurate video reading with support for array-like indexing and iteration.
- **Video Writing**: Write video files easily with `VideoWriter`, supporting multiple codecs and pixel formats.

#### HDF5 File IO
- **Lazy Loading**: Access HDF5 files with a dictionary-like interface using `lazyh5`, loading data only when accessed.
- **Nested Data Support**: Save and load nested dictionaries, including arrays, strings, and JSON-serializable objects.
- **Interactive Exploration**: Explore HDF5 file structures interactively in Jupyter notebooks.

## Installation
- via conda or mamba: `conda install conda-forge::daio`
- if you prefer pip: `pip install daio`
- optional: pandas, to save and load DataFrames (`pip install "daio[pandas]"`)
- conda: daio's `VideoWriter` (and the ffmpeg tip below) needs FFmpeg with libx264. conda-forge also has an LGPL build of FFmpeg without it; if writing fails with "unknown encoder 'libx264'", run `conda install -c conda-forge "ffmpeg=*=gpl*"`. (pip installs bundle libx264.)

## Use 

### Video IO

Write video:
```python
from daio.video import VideoReader, VideoWriter
writer = VideoWriter('/path/to/video.mp4', fps=25)
for i in range(20):
    frame = np.random.randint(0,255,size=(720,1280), dtype='uint8')
    writer.write(frame)
writer.close()
```

Read video using speed-optimized array-like indexing or iteration:
```python
reader = VideoReader('/path/to/video.mp4')
frame_7 = reader[7]
first10_frames = reader[:10]
for frame in reader:
    process_frame(frame)
reader.close()
```

Indexing is frame-accurate: `reader[i]` returns the same frame as the i-th frame read sequentially. Frames are located using the container index (mp4/mov/avi without B-frames), or the nominal frame rate (constant frame rate mp4/mov with B-frames). In other cases (e.g. variable frame rate with B-frames, dropped frames, edit lists, or mkv/ts containers), `VideoReader` first scans all packet time stamps (no decoding, but reads the whole file) to build an exact frame index. You can force this with `VideoReader(path, index='scan')`; `reader.index_source` tells you which method is used. Per-frame presentation times (in seconds) are available as `reader.frame_times`.

Every seek is verified (the frame must come from the expected position in the file, decoded time stamps must increase, and decoding must start at a real key frame). Some files cannot be seeked reliably, e.g. avi files with B-frames, files with duplicate time stamps, or intra-refresh streams. For those, `VideoReader` warns and switches to sequential decoding (`reader.seekable` becomes `False`): frames are still returned correctly, but jumping backwards decodes from the start of the file, which can be slow. Transcoding such files (e.g. `ffmpeg -i input.avi -c:v libx264 -pix_fmt yuv420p output.mp4`) makes them fast to seek again.

Read metadata tags (e.g. recording settings stored as JSON):
```python
reader.list_tags()  # {'container': {...}, 'streams': {0: {...}}}
settings = reader.read_tag('settings')  # JSON values are parsed (e.g. a dict)
reader.read_tag('handler_name', stream=0)  # a stream's tag (stream index or handler_name)
```
Which tags a file keeps depends on the container: mp4 keeps custom container tags only if written with `movflags=use_metadata_tags`, mkv stores tag names in upper case (`read_tag` ignores case), and avi drops custom tags.

Files with several video streams: pick one with `VideoReader(path, stream=...)`, by stream index (as in `list_tags()`) or by its `handler_name` tag. By default, the first video stream is read. `list_streams(path)` lists the streams of a file (index, type, name, codec, frame rate or sample rate, start time, duration; frame counts where the file states them exactly), reading only its header and index.

Note on precision: video encoding is lossy by default (`crf=23`). Grayscale frames are stored in the luma channel of `yuv420p` video, which uses the limited range 16-235, so even lossless settings (`crf=0`) can change gray values by ±1. If you need exact values, store the data in HDF5 instead, or encode RGB frames losslessly with e.g. `VideoWriter(path, codec='libx264rgb', pix_fmt='rgb24', crf=0)`.

You can also use with statements to handle file closure:
```python
with VideoWriter('/path/to/video.mp4', fps=25) as writer:
    for i in range(20):
        frame = np.random.randint(0,255,size=(720,1280), dtype='uint8')
        writer.write(frame)
#or
with VideoReader('/path/to/video.mp4') as reader:
    frame_7 = reader[7]
```

> [!TIP]
> **Recommended format for fast, reliable reading:** H.264 in MP4, without B-frames:
> `ffmpeg -i input.avi -c:v libx264 -bf 0 -pix_fmt yuv420p output.mp4`
> (with daio: `VideoWriter('output.mp4', fps=25, bf=0)`).
> MP4 files open instantly (MKV/TS files are scanned once on opening), and without B-frames each frame is located directly from the file's index. AVI files with B-frames and intra-refresh streams make `VideoReader` fall back to slow sequential reading.

#### Audio

Read audio from any file FFmpeg can open (e.g. mp4/m4a, mkv, wav, flac, mp3):
```python
from daio.video import AudioReader
with AudioReader('/path/to/video.mp4') as audio:  # first audio stream; or stream=index / handler_name
    audio.sample_rate, audio.channels, audio.nsamples
    everything = audio.read()  # float32 array, shape (channels, samples), scaled to [-1, 1]
    snippet = audio[48000:96000]  # by sample index: same samples as reading sequentially
    during_frame_7 = audio.read_time(reader.frame_times[7], reader.frame_times[8])  # same clock as VideoReader
```
Map between audio samples and video frames through time (seconds, on the clock of the file shared by all streams). Both take numbers or arrays:
```python
t = audio.sample_time(i)       # time of sample(s) i
k = reader.frame_index(t)      # frame(s) with the nearest time; rounding='floor'/'ceil', or None for a fractional index
i = audio.sample_index(reader.frame_time(k))   # sample(s) nearest to frame(s) k (same rounding options)
```
Streams can start at different times, so sample 0 does not generally belong to frame 0.
Sample `i` is the i-th decoded sample. Random access is bit-exact for uncompressed and lossless audio (wav, flac), mp3, and aac written by `VideoWriter`. Some lossy decoders synthesize noise, so samples read after a jump can differ from a sequential read: opus by about 1e-4, and aac with perceptual noise substitution (the default of FFmpeg's aac encoder) as much as the noise-like parts of the signal (encode with `-aac_pns 0` to avoid this). Before the first random access, `AudioReader` checks that the time stamps have no gaps or overlaps (for aac, mp3, alac and flac: instantly in mp4/m4a, also fragmented, else from the packet time stamps, at several thousand times real time; other codecs, e.g. opus, vorbis or wav, are decoded once, at several hundred times real time). Files with gaps (e.g. dropped audio) or overlaps, ogg files, and rare codecs not known to decode exactly after seeking (e.g. adpcm, g.722) are read by counting samples instead, with a warning. Cut-off recordings are read up to the damaged end.

### HDF5 file IO

Lazily load HDF5 with a dict-like interface (contents are only loaded when accessed):
```python
from daio.h5 import lazyh5
h5 = lazyh5('/path/to/datafile.h5')
b_loaded = h5['b']
e_loaded = h5['c']['e']
h5.keys()
```

Create a new HDF5 file (or add items to existing file by setting argument `readonly=False`):
```python
h5 = lazyh5('test.h5')
h5['a'] = 1
h5['b'] = 'hello'
h5['c'] = {} # create subgroup
h5['c']['e'] = [2,3,4]
```

Load entire HDF5-file to dict, or save dict to HDF5-file:
```python
# save dict to HDF5 file:
some_dict = dict(a = 1, b = np.random.randn(3,4,5), c = dict(g='nested'), d = 'some_string')
lazyh5('/path/to/datafile.h5').from_dict(some_dict)
# load dict from HDF5 file:
loaded = lazyh5('/path/to/datafile.h5').to_dict()
```

In Jupyter, you can interactively explore the file structure:

<img width="598" alt="image" src="https://github.com/user-attachments/assets/878d4af6-ce26-4ec3-9ba5-2701fba1c07e">


-----
<details><summary>Old interface (expand this)</summary>
    
```python
from daio.h5 import save_to_h5, load_from_h5
# save dict to HDF5 file:
some_dict = dict(a = 1, b = np.random.randn(3,4,5), c = dict(g='nested'), d = 'some_string')
save_to_h5('/path/to/datafile.h5', some_dict)
# load dict from HDF5 file:
dict_loaded = load_from_h5('/path/to/datafile.h5')
```

</details>
