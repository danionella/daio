# Run: pytest tests/test_all.py
# All functions to be tested should start with test_ prefix

import warnings

import av
import numpy as np
from daio.video import VideoReader, VideoWriter, AudioReader
from daio.h5 import lazyh5, save_to_h5, load_from_h5

def test_trivial():
    assert True == True

def test_trivial2():
    assert False == False

def test_video(tmp_path):
    filename = tmp_path / 'test_video.mp4'
    with VideoWriter(filename, fps=25) as writer:
        for i in range(20):
            frame = np.random.randint(0,255,size=(720,1280), dtype='uint8')
            writer.write(frame)
    
    with VideoReader(filename) as reader:
        assert reader.shape == (20, 720, 1280)
        assert reader.size == 20 * 720 * 1280
        for frame in reader:
            frame.mean()

def _decode_all(filename):
    """ Reference: all frames from a plain sequential decode with PyAV. """
    with av.open(str(filename)) as container:
        return [frame.to_ndarray(format='gray') for frame in container.decode(video=0)]

def _check_random_access(reader, reference, n_random=40, seed=0):
    rng = np.random.default_rng(seed)
    n = len(reference)
    indices = list(rng.integers(0, n, n_random)) + [n - 1, 3, 4, 5, 13, 12, 11, 0, -1, -2]
    for i in indices:
        assert np.array_equal(reader[int(i)], reference[i]), f'frame {i}'

def _write_video_with_gaps(filename, **kwargs):
    """ Write a video with missing frames (irregular time stamps), as produced by cameras that drop frames. """
    n = 120
    pts = [i for i in range(n) if not (40 <= i < 45) and i % 17 != 0] # drop a block of frames and every 17th frame
    with VideoWriter(filename, fps=25, g='12', **kwargs) as writer:
        for p in pts:
            frame = np.full((64, 96), (p * 2) % 256, dtype='uint8') # brightness encodes the original frame number
            writer.write(frame, pts=p)
    return pts

def test_video_irregular_timestamps(tmp_path):
    """ The i-th frame obtained by seeking must equal the i-th frame obtained by sequential reading. """
    cases = [ # (extension, writer options, expected index source in 'auto' mode)
        ('mp4', {}, 'scan'), # B-frames: container index holds decode time stamps only -> scan
        ('mp4', {'bf': '0'}, 'container'), # no B-frames: container index suffices
        ('mkv', {}, 'scan'), # no complete container index
    ]
    for ext, opts, auto_source in cases:
        filename = tmp_path / f'test_video_gaps_{len(opts)}.{ext}'
        pts = _write_video_with_gaps(filename, **opts)
        reference = _decode_all(filename)
        assert len(reference) == len(pts)
        for index in ['auto', 'scan']:
            with VideoReader(filename, index=index) as reader:
                assert reader.index_source == (auto_source if index == 'auto' else 'scan')
                assert reader.seekable
                assert reader.nframes == len(pts)
                assert np.allclose(reader.frame_times, np.array(pts) / 25)
                _check_random_access(reader, reference)
            assert all(np.array_equal(a, b) for a, b in zip(VideoReader(filename, index=index), reference))

def test_video_cfr_uses_nominal_rate(tmp_path):
    filename = tmp_path / 'test_video_cfr.mp4'
    with VideoWriter(filename, fps=25) as writer:
        for i in range(50):
            writer.write(np.full((64, 96), i * 4, dtype='uint8'))
    reference = _decode_all(filename)
    with VideoReader(filename) as reader:
        assert reader.index_source is None # constant frame rate mp4 (with B-frames): nominal frame rate, no file scan
        for i in [30, 10, 49, 11, 12, 0, 25, -1, -50]:
            assert np.array_equal(reader[i], reference[i])
        assert reader.index_source is None # negative indices must not trigger a file scan
        for i in [50, -51, 1000]:
            try:
                reader[i]
                assert False, f'no IndexError for {i}'
            except IndexError:
                pass
        assert np.array_equal(reader[7], reference[7]) and np.array_equal(reader[8], reference[8]) # state ok after errors

def _remux(src, dst, skip=0, pts_map=None):
    """ Copy packets into a new file, optionally dropping the first `skip` packets or changing time stamps. """
    with av.open(str(src)) as ic, av.open(str(dst), 'w') as oc:
        ist = ic.streams.video[0]
        ost = oc.add_stream_from_template(ist)
        for k, packet in enumerate(ic.demux(ist)):
            if packet.dts is None or k < skip:
                continue
            if pts_map is not None:
                packet.pts = packet.dts = pts_map(packet.pts)
            packet.stream = ost
            oc.mux(packet)

def _ramp_frames(n=120):
    return [np.full((64, 96), (i * 2) % 256, dtype='uint8') for i in range(n)]

def test_video_starting_mid_gop(tmp_path):
    """ Streams that do not start with a key frame (e.g. cut recordings): frames the decoder drops are not counted. """
    for bf in ['0', '2']:
        src, cut = tmp_path / f'src{bf}.mkv', tmp_path / f'cut{bf}.mkv'
        with VideoWriter(src, fps=25, g='12', bf=bf, **{'x264-params': 'repeat-headers=1'}) as writer:
            writer.write_frames(_ramp_frames())
        _remux(src, cut, skip=5)
        reference = _decode_all(cut)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with VideoReader(cut) as reader:
                assert reader.nframes == len(reference)
                _check_random_access(reader, reference)
                assert reader.seekable

def _unreliable(filename):
    """ Open a file that is expected to trigger the sequential fallback; check frames are still correct. """
    reference = _decode_all(filename)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with VideoReader(filename) as reader:
            _check_random_access(reader, reference)
            assert not reader.seekable
    assert any('seeking is not reliable' in str(w.message) for w in caught)

def test_video_avi_bframes_falls_back_to_sequential(tmp_path):
    """ avi with H.264 B-frames: decoded time stamps are not in display order, so seeking cannot be trusted. """
    filename = tmp_path / 'bframes.avi'
    with VideoWriter(filename, fps=25, g='12') as writer:
        writer.write_frames(_ramp_frames())
    _unreliable(filename)

def test_video_duplicate_timestamps_fall_back_to_sequential(tmp_path):
    src, dup = tmp_path / 'src.mkv', tmp_path / 'dup.mkv'
    with VideoWriter(src, fps=25, g='12', bf='0') as writer:
        writer.write_frames(_ramp_frames())
    step = 40 # mkv time base is 1 ms; 25 fps
    _remux(src, dup, pts_map=lambda t: t - step if (t // step) % 10 == 5 else t)
    _unreliable(dup)

def test_video_intra_refresh_falls_back_to_sequential(tmp_path):
    """ Intra refresh streams have no real key frames; frames decoded right after a seek are incomplete. """
    filename = tmp_path / 'intra_refresh.mp4'
    pattern = np.random.default_rng(0).integers(0, 255, (64, 192), dtype='uint8')
    with VideoWriter(filename, fps=25, g='24', bf='0', **{'x264-params': 'intra-refresh=1:scenecut=0'}) as writer:
        writer.write_frames([pattern[:, i:i + 96] for i in range(96)]) # smoothly moving texture
    _unreliable(filename)

def test_video_truncated_file_warns(tmp_path):
    """ A truncated recording (e.g. crashed camera) contains a damaged last packet: warn about it. """
    filename, truncated = tmp_path / 'full.avi', tmp_path / 'truncated.avi'
    with VideoWriter(filename, codec='mjpeg', fps=25, pix_fmt='yuvj420p') as writer:
        writer.write_frames(_ramp_frames(60))
    data = filename.read_bytes()
    truncated.write_bytes(data[:int(len(data) * 0.8)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with VideoReader(truncated) as reader:
            reference = []
            with av.open(str(truncated)) as container: # reference: decodable frames only
                for packet in container.demux(video=0):
                    try:
                        reference += [f.to_ndarray(format='gray') for f in packet.decode()]
                    except av.InvalidDataError:
                        pass
            for i in [10, 3, len(reference) - 1, 20]:
                assert np.array_equal(reader[i], reference[i])
            assert sum(1 for _ in reader) == len(reference)
    assert any('damaged' in str(w.message) for w in caught)

def _write_leading_frames_without_timestamps(filename, n=60, n_negative=20):
    """ mkv whose first frames have negative time stamps, which the muxer stores without time stamps. """
    from fractions import Fraction
    with av.open(str(filename), 'w', options={'avoid_negative_ts': 'disabled'}) as container:
        stream = container.add_stream('libx264', rate=25, options={'g': '12'})
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for k in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96), (k * 4) % 256, np.uint8), format='gray')
            frame.pts, frame.time_base = k - n_negative, Fraction(1, 25)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

def test_video_streams_without_timestamps(tmp_path):
    """ Files with (some) frames without time stamps are read sequentially, from paths and file objects:
    raw H.264, an mkv whose leading frames have no time stamps (seeking to 0 skips them), a raw H.264 stream cut
    mid-GOP (packets before the first key frame are not decoded) and raw MJPEG (packets without file positions). """
    import io
    raw, leading, cut, mjpeg = (tmp_path / name for name in ['raw.h264', 'leading.mkv', 'cut.h264', 'raw.mjpeg'])
    with VideoWriter(raw, fps=25, g='12', **{'x264-params': 'repeat-headers=1'}) as writer:
        writer.write_frames(_ramp_frames(60))
    _write_leading_frames_without_timestamps(leading)
    with av.open(str(raw)) as container: # a raw stream is just its packets: drop the first ones (mid-GOP cut)
        cut.write_bytes(b''.join(bytes(p) for k, p in enumerate(container.demux(video=0)) if k >= 5 and p.size))
    with VideoWriter(mjpeg, codec='mjpeg', pix_fmt='yuvj420p', fps=25) as writer:
        writer.write_frames(_ramp_frames(30))
    for filename, seekable in [(raw, False), (leading, False), (cut, False), (mjpeg, True)]:
        reference = _decode_all(filename)
        for source in [filename, open(filename, 'rb'), io.BytesIO(filename.read_bytes())]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with VideoReader(source) as reader:
                    assert reader.nframes == len(reference), (filename.name, source)
                    _check_random_access(reader, reference, n_random=10)
                    assert sum(1 for _ in reader) == len(reference) and reader.seekable == seekable
            assert seekable or any('seeking is not reliable' in str(w.message) for w in caught)
            if hasattr(source, 'close'):
                source.close()

def test_video_frame_count_corrected_when_video_ends_early(tmp_path):
    """ Without a frame index, frames are counted from packets; if fewer frames decode, the count is corrected. """
    import pytest
    filename = tmp_path / 'raw.h264'
    with VideoWriter(filename, fps=25, g='12') as writer:
        writer.write_frames(_ramp_frames(60))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reader = VideoReader(filename)
        reader._nframes_counted += 5 # simulate packets that do not decode (e.g. damaged)
        assert sum(1 for _ in reader) == 60 and reader.nframes == 60
        reader._nframes_counted += 5
        with pytest.raises(IndexError):
            reader[62] # random access past the real end also corrects the count
        assert reader.nframes == 60
    assert any('ended after 60 frames, expected 65' in str(w.message) for w in caught)

def test_video_fragmented_mp4_uses_container_index(tmp_path):
    """ Fragmented mp4 has no frame count in its header; its frame table is checked and used instead of a file scan. """
    import io
    src, frag, cut = tmp_path / 'src.mp4', tmp_path / 'fragmented.mp4', tmp_path / 'cut.mp4'
    frames = [np.full((64, 96), (i * 3) % 256, np.uint8) for i in range(300)]
    with VideoWriter(src, fps=25, g='25', bf='0') as writer:
        writer.write_frames(frames)
    with av.open(str(src)) as ic, av.open(str(frag), 'w', options={'movflags': 'delay_moov+default_base_moof', 'frag_duration': '500000'}) as oc:
        ost = oc.add_stream_from_template(ic.streams.video[0])
        for packet in ic.demux(video=0):
            if packet.dts is not None:
                packet.stream = ost
                oc.mux(packet)
    data = frag.read_bytes()
    last_data = data.rfind(b'mdat') # recording cut off in the middle of the last fragment's frame data
    cut.write_bytes(data[:last_data + (len(data) - last_data) // 2])
    with warnings.catch_warnings():
        warnings.simplefilter('error') # no warnings for a fully recorded file
        for source in [frag, io.BytesIO(frag.read_bytes())]:
            with VideoReader(source) as reader:
                assert reader.stream.frames == 0 and reader.index_source == 'container' and reader.seekable
                assert reader.nframes == 300
                _check_random_access(reader, _decode_all(frag))
    reference = [] # cut-off file (best effort): the frames that can be decoded
    with av.open(str(cut)) as container:
        for packet in container.demux(video=0):
            try:
                reference += [f.to_ndarray(format='gray') for f in packet.decode()]
            except av.InvalidDataError:
                pass
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with VideoReader(cut) as reader:
            assert reader.nframes == len(reference)
            _check_random_access(reader, reference, n_random=20)

def test_video_fragmented_mp4_open_does_not_decode_the_file(tmp_path, monkeypatch):
    """ Checking the frame table of a fragmented mp4 reads packets only: opening a file with a single key frame, or with
    a frame table that is only partly loaded at open (global_sidx), must not decode the whole file. """
    import daio.video
    src = tmp_path / 'src.mp4'
    with VideoWriter(src, fps=25, g='100000', bf='0') as writer: # a single key frame
        writer.write_frames(_ramp_frames(300))
    decoded = []
    original = daio.video.VideoReader._decode
    def counting_decode(self):
        for frame in original(self):
            decoded.append(1)
            yield frame
    monkeypatch.setattr(daio.video.VideoReader, '_decode', counting_decode)
    for movflags, expected_source in [('delay_moov+default_base_moof', 'container'), ('delay_moov+default_base_moof+global_sidx', 'scan')]:
        frag = tmp_path / f'{movflags.replace("+", "_")}.mp4'
        with av.open(str(src)) as ic, av.open(str(frag), 'w', options={'movflags': movflags, 'frag_duration': '500000'}) as oc:
            ost = oc.add_stream_from_template(ic.streams.video[0])
            for packet in ic.demux(video=0):
                if packet.dts is not None:
                    packet.stream = ost
                    oc.mux(packet)
        decoded.clear()
        with VideoReader(frag) as reader:
            assert reader.index_source == expected_source and reader.nframes == 300, movflags
            assert len(decoded) < 10, (movflags, len(decoded)) # (a few frames for calibration, not the whole file)
            assert np.array_equal(reader[299], _decode_all(frag)[299])

def _write_tagged_video(filename, options, settings):
    """ Video with a JSON container tag (e.g. recording settings), a plain container tag and stream tags. """
    import json
    with av.open(str(filename), 'w', format='mp4' if str(filename).endswith('.m4v') else None, options=options) as container:
        container.metadata['settings'] = json.dumps(settings)
        container.metadata['comment'] = 'plain text'
        stream = container.add_stream('libx264', rate=25, options={'g': '10'})
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        stream.metadata['title'] = 'top camera'
        stream.metadata['handler_name'] = 'cam0'
        for frame in _ramp_frames(60):
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='gray')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

def test_video_tags(tmp_path):
    import io, pytest
    settings = {'camera': 'cam0', 'exposure_us': 5000, 'roi': [0, 0, 96, 64]}
    files = {
        'normal.mp4': {'movflags': 'use_metadata_tags'},
        'normal.m4v': {'movflags': 'use_metadata_tags'},
        'fragmented.mp4': {'movflags': 'use_metadata_tags+delay_moov+default_base_moof', 'frag_duration': '500000'},
        'tags.mkv': {}, # (mkv stores custom tag names in upper case)
    }
    for name, options in files.items():
        _write_tagged_video(tmp_path / name, options, settings)
    data = (tmp_path / 'fragmented.mp4').read_bytes() # recording cut off mid-file
    (tmp_path / 'cut.mp4').write_bytes(data[:int(len(data) * 0.6)])
    for name in list(files) + ['cut.mp4']:
        filename = tmp_path / name
        for source in [filename, io.BytesIO(filename.read_bytes())]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore') # (the cut-off file warns about damaged data)
                reader = VideoReader(source)
            tags = reader.list_tags()
            assert set(tags) == {'container', 'streams'} and list(tags['streams']) == [0], name
            assert reader.read_tag('settings') == settings, name # JSON is parsed
            assert reader.read_tag('settings', parse_json=False).startswith('{"camera"'), name
            assert reader.read_tag('comment') == 'plain text', name # not JSON: returned as string
            assert reader.read_tag('missing') is None and reader.read_tag('missing', default=42) == 42, name
            assert reader.read_tag('handler_name', stream=0) == 'cam0', name
            # (mp4 stores a stream title as the track name, read back as 'name')
            assert reader.read_tag('name' if name.endswith(('mp4', 'm4v')) else 'title', stream='cam0') == 'top camera', name
            with pytest.raises(KeyError):
                reader.read_tag('title', stream='no such stream')
            reader.close()

def _sine(rate, seconds, channels=2):
    t = np.arange(int(rate * seconds)) / rate
    return np.stack([0.3 * np.sin(2 * np.pi * (300 + 200 * c) * t) for c in range(channels)]).astype(np.float32)

def _write_audio(filename, codec, signal, rate, frame_size=1024, gap=None, container_format=None, extra_streams=(),
                 container_options=None, codec_options=None):
    """ Write audio with PyAV (optionally with a gap in the time stamps: (frame number, samples)). Frames have the
    encoder's frame size, if it has one. Returns the frame size. """
    from fractions import Fraction
    layout = 'mono' if signal.shape[0] == 1 else 'stereo'
    with av.open(str(filename), 'w', format=container_format, options=container_options or {}) as container:
        stream = container.add_stream(codec, rate=rate, layout=layout, options=codec_options or {})
        stream.codec_context.open()
        frame_size = stream.codec_context.frame_size or frame_size
        fmt = stream.codec_context.format
        for k in range(0, signal.shape[1], frame_size):
            chunk = signal[:, k:k + frame_size]
            if fmt.name.startswith(('s16', 's32')):
                bits = 16 if fmt.name.startswith('s16') else 32
                chunk = np.round(chunk * (2 ** (bits - 1) - 1)).astype(np.int16 if bits == 16 else np.int32)
            if not fmt.is_planar:
                chunk = chunk.T.reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk), format=fmt.name, layout=layout)
            frame.sample_rate, frame.time_base = rate, Fraction(1, rate)
            frame.pts = k + (gap[1] if gap and k // frame_size >= gap[0] else 0)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return frame_size

def _decode_audio(filename, stream=None):
    """ Reference: all samples of a plain sequential PyAV decode, float32 (channels, samples). """
    from daio.video import _audio_frame_to_float
    with av.open(str(filename)) as container:
        s = container.streams.audio[0] if stream is None else container.streams[stream]
        return np.concatenate([_audio_frame_to_float(f) for f in container.decode(s)], axis=1)

def test_audio_reader(tmp_path):
    """ Random access returns the same samples as a sequential decode (bit-exact for lossless and uncompressed audio;
    aac decoders synthesize noise, so samples after a seek differ by tiny amounts). """
    import io
    rate = 48000
    signal = _sine(rate, 3)
    files = {'pcm.wav': ('pcm_s16le', 0), 'lossless.flac': ('flac', 0), 'lossless_in.mkv': ('flac', 0), 'lossy.mp3': ('libmp3lame', 0)}
    for name, (codec, tolerance) in files.items():
        _write_audio(tmp_path / name, codec, signal, rate)
    video = tmp_path / 'with_video.mp4' # aac written by VideoWriter, together with video
    with VideoWriter(video, fps=25, frame_shape=(64, 96), audio_rate=rate, audio_channels=2) as writer:
        writer.write_audio(signal)
        writer.write_frames(_ramp_frames(75))
    files['with_video.mp4'] = ('aac', 0) # (VideoWriter disables aac noise substitution)
    for name, (codec, tolerance) in files.items():
        reference = _decode_audio(tmp_path / name)
        for source in [tmp_path / name, io.BytesIO((tmp_path / name).read_bytes())]:
            with warnings.catch_warnings():
                warnings.simplefilter('error') # no warnings for regular files
                with AudioReader(source) as audio:
                    assert audio.sample_rate == rate and audio.channels == 2 and audio.seekable, name
                    assert audio.nsamples == len(audio) == reference.shape[1], name
                    assert np.array_equal(audio.read(), reference), name
                    rng = np.random.default_rng(0)
                    for start in list(rng.integers(0, reference.shape[1] - 5000, 15)) + [0, reference.shape[1] - 100]:
                        start = int(start)
                        snippet = audio[start:start + 5000]
                        expected = reference[:, start:start + 5000]
                        assert snippet.shape == expected.shape and snippet.dtype == np.float32, (name, start)
                        assert np.abs(snippet - expected).max() <= tolerance, (name, start)
                    chunks = np.concatenate([audio.read(i, i + 4800) for i in range(0, audio.nsamples, 4800)], axis=1)
                    assert np.array_equal(chunks, reference), name # sequential reading in chunks
                    assert np.allclose(audio[-1], reference[:, -1], atol=tolerance)
                    assert np.allclose(audio[100:50000:7], reference[:, 100:50000:7], atol=tolerance)
    # audio during a video frame (same clock as VideoReader.frame_times)
    with VideoReader(video) as reader, AudioReader(video) as audio:
        t = reader.frame_times
        assert audio.read_time(t[10], t[11]).shape == (2, rate // 25)

def test_audio_reader_gap_in_time_stamps(tmp_path):
    """ Sample i is the i-th decoded sample, also if the time stamps have a gap (e.g. dropped audio) or overlap, or are
    unreliable after seeking (flac in ogg): random access then counts decoded samples (with a warning), instead of
    trusting the time stamps. """
    rate = 48000
    signal = _sine(rate, 2, channels=1)
    cases = [ # name, codec, gap (frame number, samples), expected warning
        ('gap.mp4', 'flac', (10, 12000), 'overlaps in the time stamps'),
        ('gap.mkv', 'flac', (10, 12000), 'overlaps in the time stamps'),
        ('overlap.mp4', 'flac', (10, -3000), 'overlaps in the time stamps'),
        ('overlap.mkv', 'flac', (10, -3000), 'overlaps in the time stamps'),
        ('gap_before_last_frame.mp4', 'libmp3lame', (96000 // 1152, 5000), 'overlaps in the time stamps'),
        ('gap_after_first_frame.mkv', 'flac', (1, 4800), 'gap or overlap after the first frame'),
        ('gap.m4a', 'alac', (10, 12000), 'overlaps in the time stamps'),
        ('overlap.m4a', 'alac', (10, -3000), 'overlaps in the time stamps'),
        ('flac.ogg', 'flac', None, 'unreliable after seeking'),
        ('no_gap.mkv', 'flac', None, None),
        ('no_gap.mp4', 'flac', None, None),
        ('no_gap.m4a', 'alac', None, None)]
    for name, codec, gap, warning in cases:
        filename = tmp_path / name
        frame_size = _write_audio(filename, codec, signal, rate, gap=gap)
        reference = _decode_audio(filename)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with AudioReader(filename) as audio:
                assert audio.nsamples == len(audio) == reference.shape[1], name # no samples lost or added
                assert codec != 'flac' or audio.nsamples == signal.shape[1], name # (mp3 can keep encoder padding)
                for start in [100, 10 * frame_size - 300, 10 * frame_size + 5000, 70000, 20000, audio.nsamples - 3000]:
                    assert np.array_equal(audio[start:start + 3000], reference[:, start:start + 3000]), (name, start)
                assert np.array_equal(audio[-1], reference[:, -1]), name
                chunks = [audio.read(i, i + 4000) for i in range(0, audio.nsamples, 4000)]
                assert np.array_equal(np.concatenate(chunks, axis=1), reference), name
                assert np.array_equal(audio.read(), reference), name
                assert audio.seekable == (warning is None), name
        messages = [str(w.message) for w in caught]
        assert (any(warning in m for m in messages) if warning else not messages), (name, messages)

def test_audio_reader_checks_time_stamps_without_decoding(tmp_path, monkeypatch):
    """ Codecs with a guaranteed frame size (aac, mp3, alac, flac with a fixed block size) are checked for gaps without
    decoding: using the container index if it is complete (mp4, also fragmented and cut off; reading at most the end of
    the file), else the packet time stamps (mkv, or a fragmented mp4 whose index is only partly loaded on opening);
    gaps are found either way. Cut-off recordings are read up to the damaged end. """
    import daio.video
    scanned = []
    original = daio.video.AudioReader._check_packet_time_stamps
    def spy(self, *args):
        scanned.append(1)
        return original(self, *args)
    monkeypatch.setattr(daio.video.AudioReader, '_check_packet_time_stamps', spy)
    rate = 48000
    signal = _sine(rate, 2, channels=1)
    fragmented = {'movflags': 'frag_keyframe+empty_moov'}
    partly_indexed = {'movflags': 'delay_moov+default_base_moof+global_sidx', 'frag_duration': '200000'}
    cases = [(codec, ext, options) for codec in ['aac', 'alac', 'flac', 'libmp3lame']
             for ext, options in [('mp4', None), ('frag.mp4', fragmented), ('sidx.mp4', partly_indexed), ('mkv', None)]
             if not (codec == 'alac' and ext == 'mkv')]
    for codec, ext, options in cases:
        for gap in [None, (10, 3000)]:
            filename = tmp_path / f'{codec}_{gap is not None}.{ext}'
            _write_audio(filename, codec, signal, rate, gap=gap, container_options=options)
            scanned.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with AudioReader(filename) as audio:
                    assert audio._check_time_stamps() == (gap is None), (codec, ext)
                    assert audio._nsamples is None, (codec, ext) # (not decoded: the whole stream would have been counted)
                    assert bool(scanned) == (ext in ('mkv', 'sidx.mp4')), (codec, ext) # (else: from the index)
            assert any('overlaps in the time stamps' in str(w.message) for w in caught) == (gap is not None), (codec, ext)
        # a cut-off recording: read up to the damaged end, with a warning
        cut = tmp_path / f'{codec}_cut.{ext}'
        data = (tmp_path / f'{codec}_False.{ext}').read_bytes()
        cut.write_bytes(data[:len(data) * 7 // 10])
        if ext != 'frag.mp4' and ext != 'mkv':
            continue # (an mp4 cut off before its index at the end cannot be opened)
        scanned.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with AudioReader(cut) as audio:
                assert audio._check_time_stamps() and bool(scanned) == (ext == 'mkv'), (codec, ext)
                everything = audio.read()
                assert audio.nsamples == everything.shape[1] > 0, (codec, ext)
                end = audio.nsamples
                atol = 2e-3 if codec == 'aac' else 0 # (aac noise substitution: see test_audio_reader)
                assert np.allclose(audio[end - 5000:end], everything[:, end - 5000:], rtol=0, atol=atol), (codec, ext)
                assert np.allclose(audio[1000:2000], everything[:, 1000:2000], rtol=0, atol=atol), (codec, ext)
                assert audio.seekable, (codec, ext)

def test_audio_reader_opens_file_once(tmp_path, monkeypatch):
    """ Opening a file can be slow (e.g. long fragmented mp4 on a network share): AudioReader opens it once, and goes
    back to the start by seeking and decoding with a new decoder (also for aac with perceptual noise substitution,
    whose decoder synthesizes random noise). The first frames must then be those of the file, else it reopens it (e.g.
    aac in mkv: a new decoder lacks the codec delay of the stream). """
    import daio.video
    opened = []
    original_open = daio.video.av.open
    def counting_open(*args, **kwargs):
        opened.append(1)
        return original_open(*args, **kwargs)
    monkeypatch.setattr(daio.video.av, 'open', counting_open)
    rate = 48000
    signal = _sine(rate, 3, channels=1)
    fragmented = {'movflags': 'frag_keyframe+empty_moov'}
    full = tmp_path / 'full.mp3'
    _write_audio(full, 'libmp3lame', signal, rate)
    cut = tmp_path / 'cut.mp3' # (packets copied from the middle: the first frames need the bit reservoir before them)
    with original_open(str(full)) as ic, original_open(str(cut), 'w') as oc:
        ost = oc.add_stream_from_template(ic.streams.audio[0])
        for k, packet in enumerate(ic.demux(audio=0)):
            if k >= 40 and packet.size:
                packet.stream = ost
                oc.mux(packet)
    no_pns = {'aac_pns': '0'} # (as written by VideoWriter)
    noisy = np.random.default_rng(0).normal(0, 0.1, signal.shape).astype(np.float32) # (aac: noise substitution)
    cases = [('flac', 'flac.mp4', fragmented, None, True), ('alac', 'alac.m4a', None, None, True),
             ('flac', 'flac.mkv', None, None, True), ('libmp3lame', 'mp3.mp4', None, None, None), # (PyAV 17: reopens)
             (None, 'cut.mp3', None, None, None), ('aac', 'aac.mp4', None, no_pns, True),
             ('aac', 'aac.frag.mp4', fragmented, no_pns, True), ('aac', 'aac_pns.mp4', None, None, True),
             ('libopus', 'opus.mkv', None, None, None), ('aac', 'aac.mkv', None, no_pns, False)]
    for codec, name, options, codec_options, once in cases:
        filename = tmp_path / name
        if codec:
            _write_audio(filename, codec, noisy if name == 'aac_pns.mp4' else signal, rate, container_options=options,
                         codec_options=codec_options)
        reference = _decode_audio(filename)
        opened.clear()
        with AudioReader(filename) as audio:
            assert len(opened) == 1, name
            n = audio.nsamples
            for start in [n // 2, 0, 5000, n - 3000, 0, 100]: # (reads from the start go back to it)
                expected = reference[:, start:start + 3000]
                atol = {'aac_pns.mp4': 0.5, 'opus.mkv': 2e-3}.get(name, 0) # (noise synthesis after seeking)
                assert np.allclose(audio[start:start + 3000], expected, rtol=0, atol=atol), (name, start)
            assert np.array_equal(audio.read(0, 20000), reference[:, :20000]), name # (from the start: exact)
            if once is not None:
                assert (len(opened) == 1) == once, (name, len(opened)) # (else: reopened to read from the start exactly)

def test_audio_reader_never_returns_wrong_samples(tmp_path, monkeypatch):
    """ Files whose time stamps or decoders cannot be trusted after seeking are read correctly (with a warning), also
    in rare formats: e.g. RealAudio starting with silence (all time stamps 0: going back to the start by seeking cannot
    be verified by the first frames alone), decoders with state that a seek loses (adpcm, g.722), opus in ogg (wrong
    time stamps after seeking into the last page), and reads that end early after a seek. """
    import daio.video
    rng = np.random.default_rng(0)
    cases = [('real_144', 'silent_start.rm', 8000, None), ('adpcm_yamaha', 'yamaha.wav', 48000, None),
             ('g722', 'g722.wav', 16000, None), ('libopus', 'opus.ogg', 48000, 'ogg')]
    for codec, name, rate, container_format in cases:
        signal = np.concatenate([np.zeros((1, int(0.6 * rate)), np.float32), _sine(rate, 2, 1)], axis=1)
        if codec == 'libopus':
            signal = signal + 0.1 * rng.normal(size=signal.shape).astype(np.float32)
        filename = tmp_path / name
        _write_audio(filename, codec, signal, rate, container_format=container_format)
        reference = _decode_audio(filename)
        n = reference.shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with AudioReader(filename) as audio:
                assert audio.nsamples == n, name
                starts = [n // 2, 0, n - 2000, n - 1500, 10, n - 3000] + list(rng.integers(0, n - 1000, 10))
                for start in starts:
                    start = int(start)
                    assert np.array_equal(audio[start:start + 1000], reference[:, start:start + 1000]), (name, start)
                assert np.array_equal(audio.read(), reference), name
    # a read that ends early after a seek (time stamps did not match): read again by counting samples
    filename = tmp_path / 'flac.mkv'
    _write_audio(filename, 'flac', _sine(48000, 2, 1), 48000)
    reference = _decode_audio(filename)
    with AudioReader(filename) as audio:
        monkeypatch.setattr(audio, '_seek', lambda start: iter(()))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            assert np.array_equal(audio[50000:52000], reference[:, 50000:52000])
        assert not audio.seekable and any('do not match' in str(w.message) for w in caught)

def test_audio_video_time_mapping(tmp_path):
    """ Audio samples and video frames map to each other through time (seconds on the same clock), for scalars and
    arrays, with selectable rounding; also for audio with a gap in the time stamps. """
    import pytest
    rate, fps = 48000, 25
    video = tmp_path / 'av.mp4'
    with VideoWriter(video, fps=fps, frame_shape=(64, 96), audio_rate=rate, audio_channels=1) as writer:
        writer.write_audio(_sine(rate, 3, channels=1))
        writer.write_frames(_ramp_frames(3 * fps))
    with VideoReader(video) as reader, AudioReader(video) as audio:
        n, times = audio.nsamples, reader.frame_times
        # samples <-> times
        i = np.arange(0, n + 1, 7)
        assert isinstance(audio.sample_time(5), float) and isinstance(audio.sample_index(0.5), int)
        assert audio.sample_index(audio.sample_time(1000) + 0.6 / rate) == 1001 # (nearest sample by default)
        assert np.allclose(audio.sample_time(i), audio.start_time + i / rate)
        assert np.array_equal(audio.sample_index(audio.sample_time(i)), i)
        t = audio.sample_time(1000) + 0.3 / rate # between samples 1000 and 1001
        assert [audio.sample_index(t, r) for r in ['floor', 'ceil', 'round']] == [1000, 1001, 1000]
        assert np.isclose(audio.sample_index(t, rounding=None), 1000.3)
        assert audio.sample_index(-10.0) == 0 and audio.sample_index(1e6) == n # (clipped)
        with pytest.raises(IndexError):
            audio.sample_time(n + 1)
        # frames <-> times
        k = np.arange(len(times))
        for rounding in ['floor', 'ceil', 'round']:
            assert np.array_equal(reader.frame_index(times, rounding), k), rounding
        mid = (times[:-1] + times[1:]) / 2
        assert np.array_equal(reader.frame_index(mid - 1e-4), k[:-1]) and np.array_equal(reader.frame_index(mid + 1e-4), k[1:])
        assert np.array_equal(reader.frame_index(mid, 'floor'), k[:-1])
        assert np.array_equal(reader.frame_index(mid, 'ceil'), k[1:])
        assert np.allclose(reader.frame_index(mid, rounding=None), k[:-1] + 0.5)
        assert reader.frame_index(times[0] - 0.4 / fps) == 0 and reader.frame_index(times[0] - 0.6 / fps) == 0
        for rounding in ['floor', 'ceil', 'round']: # (never negative)
            assert np.all(reader.frame_index(times[0] - np.array([1e-3, 1, 1e6]), rounding) == 0), rounding
        assert reader.frame_index(times[0] - 0.5 / fps, rounding=None) < 0 # (fractional: not clipped)
        assert reader.frame_index(times[-1] + 0.6 / fps) == len(times) == reader.frame_index(times[-1] + 1, 'ceil')
        assert reader.frame_index(times[0] - 1, 'floor') == 0 # (never negative)
        assert np.all(reader.frame_index(times[0] - np.array([1e-3, 1, 1e6]), 'floor') == 0)
        assert isinstance(reader.frame_index(1.0), int)
        assert reader.frame_time(7) == times[7] and isinstance(reader.frame_time(7), float)
        assert np.array_equal(reader.frame_time([3, -1]), times[[3, -1]])
        assert np.array_equal(reader.frame_index(reader.frame_time(k)), k)
        with pytest.raises(IndexError):
            reader.frame_time(len(times))
        with pytest.raises(ValueError): # (frame times are read-only: the reader's own)
            reader.frame_times[0] = 1.0
        # the samples read during frame k are exactly those whose time falls within frame k
        frame_of_sample = reader.frame_index(audio.sample_time(np.arange(n)), 'floor')
        bounds = audio.sample_index(np.append(times, times[-1] + 1 / fps), 'ceil')
        for j in range(len(times)):
            assert np.all(frame_of_sample[bounds[j]:bounds[j + 1]] == j), j
            assert audio.read_time(times[j], times[j] + 1 / fps).shape[1] == bounds[j + 1] - bounds[j] == rate // fps
    # audio with a gap in the time stamps: times jump across the gap
    gapped = tmp_path / 'gap.mkv'
    frame_size = _write_audio(gapped, 'flac', _sine(rate, 2, channels=1), rate, gap=(10, 12000))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with AudioReader(gapped) as audio:
            first_after = 10 * frame_size
            step = audio.sample_time(first_after) - audio.sample_time(first_after - 1)
            assert abs(step * rate - 12001) < rate * 1e-3 # (mkv time stamps: 1 ms)
            assert audio.sample_index(audio.sample_time(first_after) - 0.1) == first_after # time in the gap
            i = np.arange(0, audio.nsamples, 13)
            assert np.array_equal(audio.sample_index(audio.sample_time(i)), i)
            edges = audio.start_time + np.arange(0, 2.5, 0.04)
            assert np.array_equal(np.concatenate([audio.read_time(a, b) for a, b in zip(edges[:-1], edges[1:])], axis=1),
                                  audio.read())

def test_videowriter_unsupported_audio_rate(tmp_path):
    """ An audio sample rate the encoder does not support raises a ValueError (PyAV crashed when encoding with an
    encoder that failed to open). Run in a subprocess, so that a crash fails this test only. """
    import os, subprocess, sys, textwrap
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
    script = textwrap.dedent(f"""
        import sys, numpy as np
        sys.path.insert(0, {src!r})
        from daio.video import VideoWriter, VideoReader
        frames = [np.full((64, 96, 3), 5 * i, np.uint8) for i in range(10)]
        try: # aac at 25600 Hz, given to VideoWriter
            with VideoWriter({str(tmp_path / 'a.mp4')!r}, fps=25, audio_rate=25600) as writer:
                writer.write_frames(frames)
                writer.write_audio(np.zeros(10240, np.float32))
        except ValueError as e:
            assert '25600' in str(e) and '48000' in str(e), e # (lists the supported rates)
            print('raised 1')
        writer = VideoWriter({str(tmp_path / 'b.mp4')!r}, fps=25) # aac at 25600 Hz, given to write_audio
        try:
            writer.write_audio(np.zeros(10240, np.float32), audio_rate=25600)
        except ValueError:
            print('raised 2')
        writer.write_frames(frames) # (the writer still works)
        writer.close()
        assert VideoReader({str(tmp_path / 'b.mp4')!r}).nframes == 10
        try: # an encoder without a list of rates that fails to open
            with VideoWriter({str(tmp_path / 'c.mp4')!r}, fps=25, frame_shape=(64, 96)) as writer:
                writer.write_audio(np.zeros(1000, np.float32), audio_rate=2000000,
                                   stream_args=dict(codec_name='flac', rate=2000000, layout='mono'))
        except ValueError:
            print('raised 3')
    """)
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.split() == ['raised', '1', 'raised', '2', 'raised', '3'], result.stdout

def test_list_streams(tmp_path):
    """ list_streams describes each stream from the header and index; frame counts only where they are exact. """
    import io
    from daio.video import list_streams
    rate = 48000
    video = tmp_path / 'av.mp4'
    with VideoWriter(video, fps=25, frame_shape=(64, 96), audio_rate=rate, audio_channels=2) as writer:
        writer.write_audio(_sine(rate, 2))
        writer.write_frames(_ramp_frames(50))
    fragmented = tmp_path / 'frag.mp4'
    with av.open(str(video)) as ic, av.open(str(fragmented), 'w', options={'movflags': 'frag_keyframe+empty_moov'}) as oc:
        ost = oc.add_stream_from_template(ic.streams.video[0])
        for packet in ic.demux(video=0):
            if packet.dts is not None:
                packet.stream = ost
                oc.mux(packet)
    for source in [video, io.BytesIO(video.read_bytes())]:
        v, a = list_streams(source)
        assert (v['index'], v['type'], v['codec'], v['fps'], v['width'], v['height']) == (0, 'video', 'h264', 25, 96, 64)
        assert v['frames'] == 50 and abs(v['duration'] - 2) < 0.05 and v['start_time'] == 0
        assert (a['index'], a['type'], a['codec'], a['sample_rate'], a['channels']) == (1, 'audio', 'aac', rate, 2)
        assert 'frames' not in a and abs(a['duration'] - 2) < 0.05
    assert [s['frames'] for s in list_streams(fragmented)] == [50] # (fragmented mp4: counted from the index)
    # names as accepted by stream=, and no frame counts where the file does not count frames exactly (mkv)
    mkv = tmp_path / 'named.mkv'
    with av.open(str(mkv), 'w') as container:
        for name in ['camA', 'camB']:
            vs = container.add_stream('libx264', rate=25)
            vs.width, vs.height, vs.pix_fmt = 96, 64, 'yuv420p'
            vs.metadata['handler_name'] = name
        for i in range(10):
            for vs in container.streams.video:
                frame = av.VideoFrame.from_ndarray(np.full((64, 96), 100, np.uint8), format='gray')
                frame.pts = i
                for packet in vs.encode(frame.reformat(format='yuv420p')):
                    container.mux(packet)
        for vs in container.streams.video:
            for packet in vs.encode():
                container.mux(packet)
    listed = list_streams(mkv)
    assert [(s['index'], s['name'], s['frames']) for s in listed] == [(0, 'camA', None), (1, 'camB', None)]
    with VideoReader(mkv, stream=listed[1]['name']) as reader:
        assert reader.nframes == 10

def test_reader_stream_selection(tmp_path):
    """ VideoReader and AudioReader read a selected stream: by stream index, or by handler_name. """
    import pytest
    from fractions import Fraction
    filename = tmp_path / 'streams.mkv'
    rate = 16000
    signals = [_sine(rate, 1, channels=1), 0.5 * _sine(rate, 1, channels=1)[:, ::-1].copy()]
    with av.open(str(filename), 'w') as container:
        video_streams = []
        for k, name in enumerate(['camA', 'camB']):
            vs = container.add_stream('libx264', rate=25, options={'g': '10'})
            vs.width, vs.height, vs.pix_fmt = 96, 64, 'yuv420p'
            vs.metadata['handler_name'] = name
            video_streams.append(vs)
        audio_streams = []
        for name in ['micA', 'micB']:
            aus = container.add_stream('flac', rate=rate, layout='mono')
            aus.metadata['handler_name'] = name
            audio_streams.append(aus)
        for i in range(25):
            for k, vs in enumerate(video_streams):
                frame = av.VideoFrame.from_ndarray(np.full((64, 96), 40 + 120 * k, np.uint8), format='gray')
                frame.pts = i
                for packet in vs.encode(frame):
                    container.mux(packet)
        for k, aus in enumerate(audio_streams):
            for j in range(0, rate, 1024):
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray((signals[k][:, j:j + 1024] * 32767).astype(np.int16)), format='s16', layout='mono')
                frame.sample_rate, frame.time_base, frame.pts = rate, Fraction(1, rate), j
                for packet in aus.encode(frame):
                    container.mux(packet)
        for s in video_streams + audio_streams:
            for packet in s.encode():
                container.mux(packet)
    with av.open(str(filename)) as container:
        index = {s.metadata.get('handler_name', s.metadata.get('HANDLER_NAME')): s.index for s in container.streams}
    for selection, brightness in [(None, 40), (index['camB'], 160), ('camB', 160)]:
        with VideoReader(filename, stream=selection) as reader:
            assert abs(reader[5].mean() - brightness) < 3, selection
    assert tuple(VideoReader.static_shape(filename, stream='camB')[1:]) == (64, 96)
    for selection, k in [(None, 0), (index['micB'], 1), ('micB', 1)]:
        with AudioReader(filename, stream=selection) as audio:
            assert np.array_equal(audio.read(), _decode_audio(filename, stream=index[['micA', 'micB'][k]])), selection
    with pytest.raises(ValueError): # not a video stream
        VideoReader(filename, stream=index['micA'])
    with pytest.raises(ValueError): # not an audio stream
        AudioReader(filename, stream=index['camA'])
    with pytest.raises(KeyError):
        AudioReader(filename, stream='no such stream')

def test_video_slicing_and_iteration(tmp_path):
    filename = tmp_path / 'slicing.mp4'
    with VideoWriter(filename, fps=25, g='12') as writer:
        writer.write_frames(_ramp_frames(40))
    ref = np.array(_decode_all(filename))
    with VideoReader(filename) as r:
        assert len(r) == 40
        for sl in [slice(None), slice(-3, None), slice(None, None, 5), slice(18, 60), slice(30, 10, -4), slice(5, 5)]:
            out = r[sl]
            assert out.shape == ref[sl].shape and np.array_equal(out, ref[sl]), sl
        assert np.array_equal(r[[3, 1, 30, -1]], ref[[3, 1, 30, -1]])
        assert np.array_equal(r[np.arange(4)], ref[:4])
        assert np.array_equal(r[0:1, :10], ref[0:1, :10]) # frame axis is kept for slices
        assert np.array_equal(r[2, :10, 5:8], ref[2, :10, 5:8])
        assert np.array_equal(r[5:9, 3], ref[5:9, 3])
        # each loop keeps its own position
        assert np.array_equal(np.array(list(r)), ref)
        pairs = list(zip(r, r))
        assert len(pairs) == 40 and all(np.array_equal(a, b) for a, b in pairs)
        count = 0
        for a in r[:3]:
            for b in r:
                count += 1
        assert count == 3 * 40
        outer = [np.array_equal(a, ref[i]) for i, a in enumerate(r) if [b for b in r[:2]]]
        assert all(outer) and len(outer) == 40

def test_video_iteration_propagates_errors(tmp_path):
    filename = tmp_path / 'err.mp4'
    with VideoWriter(filename, fps=25) as writer:
        writer.write_frames(_ramp_frames(5))
    try:
        for _ in VideoReader(filename, format='notaformat'):
            pass
        assert False, 'error was swallowed'
    except ValueError:
        pass

def test_video_scan_notice(tmp_path, capsys, monkeypatch):
    """ A one-line notice is printed when a large file is scanned to build a frame index. """
    import daio.video
    filename = tmp_path / 'test_video_gaps.mkv'
    _write_video_with_gaps(filename)
    VideoReader(filename, index='scan')
    assert capsys.readouterr().out == '' # small file: no notice
    monkeypatch.setattr(daio.video, 'SCAN_NOTICE_BYTES', 0)
    VideoReader(filename, index='scan')
    out = capsys.readouterr().out
    assert out.count('\n') == 1 and 'test_video_gaps.mkv' in out and 'GB' in out

def test_video_failed_init_no_spurious_del_error(tmp_path):
    """ If opening fails, the original exception is raised and __del__ does not raise a second error. """
    import gc, sys
    unraisable = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        try:
            VideoReader(tmp_path / 'nonexistent.mp4')
        except FileNotFoundError:
            pass
        try:
            VideoWriter(tmp_path / 'video.notaformat')
        except ValueError:
            pass
        gc.collect()
    finally:
        sys.unraisablehook = old_hook
    assert unraisable == [], [str(u.exc_value) for u in unraisable]

def _run_isolated(code):
    """ Run code in a fresh interpreter (importing daio from the same location as this test session). """
    import os, subprocess, sys, daio
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(daio.__file__)), os.environ.get('PYTHONPATH', '')]))
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=120)

def test_videowriter_frame_sizes(tmp_path):
    import pytest
    # odd sizes with libx264/yuv420p raise a clear error, and closing does not crash the interpreter (subprocess)
    result = _run_isolated(f"""
import numpy as np
from daio.video import VideoWriter
for frame_shape in [None, (65, 97)]:
    try:
        with VideoWriter({str(tmp_path / 'odd.mp4')!r}, frame_shape=frame_shape) as writer:
            writer.write(np.zeros((65, 97), np.uint8))
    except ValueError as e:
        assert 'even' in str(e), e
    else:
        raise AssertionError('no error')
print('ok')
""")
    assert result.returncode == 0 and 'ok' in result.stdout, result.stderr[-2000:]
    # codecs / pixel formats that support odd sizes keep working
    for codec, pix_fmt, ext in [('libx264', 'yuv444p', 'mp4'), ('ffv1', 'yuv420p', 'mkv'), ('mpeg4', 'yuv420p', 'avi'), ('mjpeg', 'yuvj420p', 'avi')]:
        filename = tmp_path / f'odd_{codec}.{ext}'
        with VideoWriter(filename, codec=codec, pix_fmt=pix_fmt) as writer:
            writer.write_frames([np.full((65, 97), i * 50, np.uint8) for i in range(3)])
        assert VideoReader(filename).shape == (3, 65, 97), codec
    # frames of a different shape raise (they used to be rescaled silently)
    for frame_shape in [None, (64, 96)]:
        with VideoWriter(tmp_path / 'shape.mp4', frame_shape=frame_shape) as writer:
            writer.write(np.zeros((64, 96), np.uint8))
            for bad in [np.zeros((128, 192), np.uint8), np.zeros((32, 96, 3), np.uint8)]:
                with pytest.raises(ValueError, match='shape'):
                    writer.write(bad)

def _audio_info(filename):
    with av.open(str(filename)) as container:
        return {s.type: (s.codec_context.layout.name if s.type == 'audio' else s.frames, round(float(s.duration * s.time_base), 2))
                for s in container.streams}

def test_videowriter_audio(tmp_path):
    import pytest
    sr = 44100
    t = np.arange(sr) / sr
    stereo = (0.5 * np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)])).astype(np.float32)
    frame = np.zeros((64, 96), np.uint8)
    # audio only: mono/stereo, int16/float, 1-d/2-d
    for name, chunk in {'mono_int16_1d': (stereo[0] * 32767).astype(np.int16), 'mono_float_2d': stereo[:1],
                        'stereo_int16': (stereo * 32767).astype(np.int16), 'stereo_float64': stereo.astype(np.float64)}.items():
        with VideoWriter(tmp_path / f'{name}.mp4') as writer:
            for i in range(3):
                writer.write_audio(chunk, sr)
        assert _audio_info(tmp_path / f'{name}.mp4') == {'audio': ('mono' if 'mono' in name else 'stereo', 3.0)}, name
    # audio and video: declare the stream that is written second (or both); with frame_shape, video is stream 0
    for kwargs, audio_first in [({'frame_shape': (64, 96)}, True), ({'audio_rate': sr, 'audio_channels': 2}, False),
                                ({'frame_shape': (64, 96), 'audio_rate': sr, 'audio_channels': 2}, True)]:
        filename = tmp_path / f'av_{len(kwargs)}_{audio_first}.mp4'
        with VideoWriter(filename, **kwargs) as writer:
            for second in range(3):
                if audio_first:
                    writer.write_audio(stereo, sr)
                writer.write_frames([frame] * 25)
                if not audio_first:
                    writer.write_audio(stereo)
        assert _audio_info(filename) == {'video': (75, 3.0), 'audio': ('stereo', 3.0)}, kwargs
        if 'frame_shape' in kwargs:
            with av.open(str(filename)) as container:
                assert container.streams[0].type == 'video'
    # undeclared second stream: clear errors (streams cannot be added once data was written)
    with VideoWriter(tmp_path / 'audio_first.mp4') as writer:
        writer.write_audio(stereo, sr)
        with pytest.raises(ValueError, match='frame_shape'):
            writer.write(frame)
    with VideoWriter(tmp_path / 'video_first.mp4') as writer:
        writer.write_frames([frame] * 50)
        with pytest.raises(ValueError, match='audio_rate'):
            writer.write_audio(stereo, sr)
    assert VideoReader(tmp_path / 'video_first.mp4').nframes == 50 # the video is still written
    # the audio stream uses the given sample rate; channel mismatches raise
    with VideoWriter(tmp_path / 'rate48k.mp4', audio_rate=48000) as writer:
        writer.write_audio(np.zeros(48000, np.float32))
    with av.open(str(tmp_path / 'rate48k.mp4')) as container:
        assert container.streams.audio[0].rate == 48000
    with pytest.raises(ValueError, match='channels'):
        with VideoWriter(tmp_path / 'channels.mp4', audio_rate=sr) as writer:
            writer.write_audio(stereo)

def test_videowriter_validation(tmp_path):
    import pytest
    from fractions import Fraction
    frame = np.zeros((64, 96), np.uint8)
    with VideoWriter(tmp_path / 'pts.mp4') as writer:
        writer.write_frames([np.full((64, 96), i * 8, np.uint8) for i in range(30)])
        for pts, match in [(5, 'pts must increase'), (31.5, 'integer')]: # decreasing pts used to drop frames silently
            with pytest.raises(ValueError, match=match):
                writer.write(frame, pts=pts)
    assert VideoReader(tmp_path / 'pts.mp4').nframes == 30
    with VideoWriter(tmp_path / 'pts_mixed.mp4') as writer: # explicit pts followed by automatic pts
        for pts in [10, None, None]:
            writer.write(frame, pts=pts)
    with VideoReader(tmp_path / 'pts_mixed.mp4', index='scan') as reader:
        assert reader.nframes == 3 and np.allclose(np.diff(reader.frame_times), 1 / 25)
    # frame rates: floats become fractions (low rates are not rounded to 0); invalid rates raise
    for fps, expected in [(29.97, Fraction(2997, 100)), (30000 / 1001, Fraction(30000, 1001)), (1e-4, Fraction(1, 10000))]:
        with VideoWriter(tmp_path / 'fps.mkv', fps=fps) as writer:
            writer.write(frame)
        assert writer.fps == expected, fps
    for fps in [0, -1, 0.0, float('nan')]:
        with pytest.raises(ValueError):
            VideoWriter(tmp_path / 'badfps.mp4', fps=fps)
    # codec options: non-string values are converted, None values ignored
    with VideoWriter(tmp_path / 'options.mp4', crf=18, tune=None) as writer:
        writer.write(frame)
    assert 'libx264' in VideoWriter.codecs_available # also works on the class
    with pytest.raises(ValueError, match='closed'):
        writer.write(frame)

def test_videowriter_close_and_warnings(tmp_path):
    import pytest
    frame = np.zeros((64, 96), np.uint8)
    # errors while flushing are raised by close() (not swallowed); closing again is a no-op
    writer = VideoWriter(tmp_path / 'flush.mp4')
    writer.write(frame)
    writer._mux_packets = lambda packets: (_ for _ in ()).throw(RuntimeError('flush failed'))
    with pytest.raises(RuntimeError, match='flush failed'):
        writer.close()
    writer.close()
    # ... but they do not replace an exception raised inside the with-block
    class MyError(Exception):
        pass
    with pytest.raises(MyError), pytest.warns(UserWarning, match='closing'):
        with VideoWriter(tmp_path / 'masked.mp4') as writer:
            writer.write(frame)
            writer._mux_packets = lambda packets: (_ for _ in ()).throw(RuntimeError('flush failed'))
            raise MyError()
    # empty writers warn, once per file (also with a declared audio stream); a failed __init__ does not
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('default')
        for name in ['empty1.mp4', 'empty2.mp4']:
            VideoWriter(tmp_path / name).close()
        VideoWriter(tmp_path / 'empty_audio.mp4', audio_rate=44100).close()
    assert sum('no file was written' in str(w.message) for w in caught) == 3
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError):
            VideoWriter(tmp_path / 'bad.mp4', fps=float('nan'))
        import gc; gc.collect()

def test_import_does_not_change_warning_filters():
    result = _run_isolated("""
import warnings
import numpy, av, h5py, hdf5plugin # dependencies may add their own filters
warnings.filterwarnings('error', category=RuntimeWarning)
before = list(warnings.filters)
import daio.video, daio.h5
assert warnings.filters == before, warnings.filters[:3]
print('ok')
""")
    assert result.returncode == 0 and 'ok' in result.stdout, result.stderr[-2000:]

def test_hdf5(tmp_path):
    data = {
        'a': 1,
        'b': 'hello',
        'c': np.random.rand(3),
        'd': np.random.rand(3,3),
        'e': {
            'f': 2,
            'g': 'world',
            'h': np.random.rand(3),
            'i': np.random.rand(3,3),
        }
    }
    filename = tmp_path / 'test.h5'
    save_to_h5(filename, data)
    data2 = load_from_h5(filename)

    assert data['e']['g'] == data2['e']['g']

def test_video_writer_reader(tmp_path):
    """Test writing and reading a video file."""
    filename = tmp_path / 'test_video_writer_reader.mp4'
    frames = [np.random.randint(0, 255, size=(480, 640), dtype='uint8') for _ in range(10)]

    # Write video
    with VideoWriter(filename, fps=30) as writer:
        for frame in frames:
            writer.write(frame)

    # Read video
    with VideoReader(filename) as reader:
        assert reader.nframes == len(frames)
        for i, frame in enumerate(reader):
            pass

def test_video_static_shape(tmp_path):
    """Test static shape retrieval for a video file."""
    filename = tmp_path / 'test_video_static_shape.mp4'
    frames = [np.random.randint(0, 255, size=(480, 640), dtype='uint8') for _ in range(5)]

    # Write video
    with VideoWriter(filename, fps=25) as writer:
        for frame in frames:
            writer.write(frame)

    # Check static shape
    shape = VideoReader.static_shape(filename)
    assert shape[0] == len(frames)
    assert np.all(shape[1:] == (480, 640))

def test_lazyh5_basic_operations(tmp_path):
    """Test basic operations with lazyh5."""
    filename = tmp_path / 'test_lazyh5.h5'
    data = {
        'int': 42,
        'float': 3.14,
        'string': 'hello',
        'array': np.random.rand(3, 3),
        'nested': {'key': 'value'}
    }

    # Save data
    h5 = lazyh5(filename, readonly=False, erase_existing=True)
    h5.from_dict(data)

    # Load data
    h5_loaded = lazyh5(filename)
    assert h5_loaded['int'] == data['int']
    assert h5_loaded['float'] == data['float']
    assert h5_loaded['string'] == data['string']
    assert np.array_equal(h5_loaded['array'], data['array'])
    assert h5_loaded['nested']['key'] == data['nested']['key']

def test_lazyh5_remove_key(tmp_path):
    """Test removing a key from lazyh5."""
    filename = tmp_path /  'test_lazyh5_remove.h5'
    data = {'key1': 'value1', 'key2': 'value2'}

    # Save data
    h5 = lazyh5(filename, readonly=False)
    h5.from_dict(data)

    # Remove a key
    h5.remove_key('key1')
    assert 'key1' not in h5.keys()
    assert h5['key2'] == 'value2'

def test_hdf5_serialization(tmp_path):
    """Test saving and loading nested dictionaries with serialization."""
    filename = tmp_path /  'test_hdf5_serialization.h5'
    data = {
        'a': np.random.rand(5),
        'b': {'nested': np.random.rand(3, 3)},
        'c': 'test_string'
    }

    # Save data
    save_to_h5(filename, data, serialize=True)

    # Load data
    loaded_data = load_from_h5(filename)
    assert np.array_equal(loaded_data['a'], data['a'])
    assert np.array_equal(loaded_data['b']['nested'], data['b']['nested'])
    assert loaded_data['c'] == data['c']


def test_hdf5_numpy_to_native(tmp_path):
    import h5py
    data = {'a': np.float32(1.5), 'b': {'c': np.int32(3)}, 'd': [np.float32(1), np.float32(2)], 'e': np.arange(3)}
    filename = tmp_path / 'test_native.h5'
    save_to_h5(filename, data, convert_numpy_to_native=True, verbosity=0)
    with h5py.File(filename, 'r') as f:
        assert 'json_type' not in f['a'].attrs   # stored as an HDF5 scalar, not serialized
        assert 'json_type' not in f['b/c'].attrs
    data2 = load_from_h5(filename)
    assert data2['a'] == 1.5 and data2['b']['c'] == 3
    assert np.array_equal(data2['d'], [1., 2.]) and np.array_equal(data2['e'], np.arange(3))


def test_h5_subgroups_and_h5path(tmp_path):
    """ Writes into subgroups and h5path handling (paths used to be joined without '/'). """
    filename = tmp_path / 'subgroups.h5'
    h5 = lazyh5(filename)
    h5['c'] = {}
    h5['c']['e'] = [2, 3, 4]
    h5['c']['x'] = {'y': 1}
    h5['c']['j'] = [1, None]
    h5['c']['x']['z'] = {'deep': 'value'}
    sub = lazyh5(filename)['c'].to_dict()
    assert sub['x'] == {'y': 1, 'z': {'deep': 'value'}} and sub['j'] == [1, None] and list(sub['e']) == [2, 3, 4]
    for path in ['/c', 'c', '/c/', 'c/']:
        assert load_from_h5(filename, h5path=path)['j'] == [1, None]
    save_to_h5(filename, {'z': 2}, h5path='/newgrp/sub', file_mode='a', verbosity=0) # the group is created
    assert load_from_h5(filename)['newgrp']['sub']['z'] == 2


def test_h5_lazyh5_decodes_like_load_from_h5(tmp_path):
    filename = tmp_path / 'serialized.h5'
    save_to_h5(filename, {'none': None, 'lst': [1, None], 'bools': [True, False], 'd': {'k': [{'a': 1}]}, '_meta': 5}, verbosity=0)
    h5 = lazyh5(filename)
    assert h5['none'] is None and h5['lst'] == [1, None] and h5['bools'] == [True, False]
    assert h5['d'].to_dict() == load_from_h5(filename)['d'] and h5.d.k == [{'a': 1}]
    assert h5._meta == 5 # attribute access also works for keys starting with '_'


def test_h5_dataframe(tmp_path):
    import pytest
    pd = pytest.importorskip('pandas')
    filename = tmp_path / 'df.h5'
    df = pd.DataFrame({'a': [1.5, 2.5], 'b': [3, 4]}, index=[10, 20])
    save_to_h5(filename, {'df': df, 'g': {'df': df}}, verbosity=0)
    for loaded in [load_from_h5(filename)['df'], lazyh5(filename)['g']['df']]:
        assert loaded.index.tolist() == [10, 20] and loaded.equals(df)


def test_h5_failed_saves_keep_existing_data(tmp_path):
    """ Items that cannot be saved raise before the file is opened, so an existing file is not truncated. """
    import pytest
    filename = tmp_path / 'precious.h5'
    save_to_h5(filename, {'precious': np.arange(3)}, verbosity=0)
    cases = [
        ({'a': 1, 'b': {'c': {1, 2}}}, {}, TypeError), # a set is not JSON serializable
        ({1: 'a'}, {}, TypeError), # keys must be str
        ({'a': 1, '': 2}, {}, ValueError), ({'.': 1}, {}, ValueError), ({'a': 1, 'a/b': 2}, {}, ValueError), # invalid keys
        ({'a': np.arange(4)}, {'compression': 'foo'}, ValueError), # unavailable compression filter
        ({'s': 'a\x00b'}, {}, TypeError), ({'b': b'\xff\x00'}, {}, TypeError), ({'l': [b'ab\x00']}, {}, TypeError), # NUL/binary
        ({'u': np.array(['a'])}, {}, TypeError), ({'c': 1 + 2j}, {}, TypeError), # no HDF5 / JSON equivalent
    ]
    for bad, kwargs, error in cases:
        with pytest.raises(error):
            save_to_h5(filename, bad, verbosity=0, **kwargs)
        assert list(load_from_h5(filename)) == ['precious'], bad
    with pytest.raises(ValueError, match='already exists'): # append mode: existing keys are checked before writing
        save_to_h5(filename, {'new': 1, 'precious': 2}, file_mode='a', verbosity=0)
    assert list(load_from_h5(filename)) == ['precious']


def test_h5_failed_writes_are_cleaned_up(tmp_path, monkeypatch):
    """ Writes that fail midway leave no partial items behind, and overwrites never lose the original. """
    import pytest, h5py
    import daio.h5
    original_write, original_move = daio.h5._write_node, h5py.Group.move
    def failing_write(fail_key, create_group=False):
        def write(group, key, node):
            if key == fail_key:
                if create_group:
                    group.create_group(key.split('/')[0]) # (h5py creates intermediate groups before failing)
                raise OSError('simulated write error')
            original_write(group, key, node)
        return write
    h5 = lazyh5(tmp_path / 'cleanup.h5')
    for data, fail_key, nested in [({'y': {'ok': 1, 'bad': 2}}, 'bad', False), ({'a/b': 1}, 'a/b', True)]:
        monkeypatch.setattr(daio.h5, '_write_node', failing_write(fail_key, nested))
        with pytest.raises(OSError):
            h5.from_dict(data)
        monkeypatch.undo()
        assert h5.keys() == [], data
    h5['x'] = np.arange(5)
    monkeypatch.setattr(daio.h5, '_write_node', lambda group, key, node: (original_write(group, key, node), 1 / 0))
    with pytest.raises(ZeroDivisionError): # overwrite fails while writing the replacement
        h5.from_dict({'x': np.zeros(3)}, overwrite=True)
    monkeypatch.undo()
    monkeypatch.setattr(h5py.Group, 'move', lambda self, src, dst: (_ for _ in ()).throw(KeyboardInterrupt) if src.startswith('__daio_tmp_') else original_move(self, src, dst))
    with pytest.raises(KeyboardInterrupt): # overwrite interrupted while swapping
        h5.from_dict({'x': np.zeros(3)}, overwrite=True)
    monkeypatch.undo()
    assert np.array_equal(h5['x'], np.arange(5)) and h5.keys() == ['x']
    h5.from_dict({'x': 'new'}, overwrite=True)
    assert h5['x'] == 'new' and h5.keys() == ['x']
    for error in [ValueError, AttributeError]: # (AttributeError: backward compatible)
        with pytest.raises(error, match='already exists'):
            h5['x'] = 1


def test_h5_types(tmp_path):
    import h5py
    filename = tmp_path / 'types.h5'
    data = {
        'bytes_ascii': b'abc', 'bytes_list': [b'ab', b'cd'], # stored as HDF5 strings (load as str, as before)
        'str_list': [np.str_('a'), 'bc'],
        'mixed_list': [1, 'a'], # must not be converted to ['1', 'a']
        'int_float_list': [1, 2.5], # float array
        'bigint': 2**70, 'bigint_list': [-1, 2**63 + 1], # beyond int64 / float64 precision: stored exactly as JSON
        'np_float32': np.float32(1.5), # numpy scalars other than int64/float64: JSON (as before)
        'arrays_list': [np.zeros(2), np.ones(3)],
        'zero_d': np.array(5),
    }
    with warnings.catch_warnings():
        warnings.simplefilter('error') # no (misleading) compression warnings
        save_to_h5(filename, data, compression='gzip', verbosity=0)
    loaded = load_from_h5(filename)
    assert loaded['bytes_ascii'] == 'abc' and list(loaded['bytes_list']) == ['ab', 'cd'] and list(loaded['str_list']) == ['a', 'bc']
    assert loaded['mixed_list'] == [1, 'a'] and loaded['int_float_list'].dtype == np.float64
    assert loaded['bigint'] == 2**70 and loaded['bigint_list'] == [-1, 2**63 + 1]
    assert loaded['np_float32'] == 1.5 and loaded['arrays_list'] == [[0, 0], [1, 1, 1]] and loaded['zero_d'] == 5
    with h5py.File(filename, 'a') as f: # non-ASCII bytes stored as HDF5 strings (by earlier versions) load as bytes
        f.create_dataset('old_bytes', data=b'\xff\x01')
    assert load_from_h5(filename)['old_bytes'] == b'\xff\x01'


def test_lazyh5_robustness(tmp_path, monkeypatch):
    import copy, pickle, pytest
    filename = tmp_path / 'robust.h5'
    h5 = lazyh5(filename) # file does not exist yet
    assert len(h5) == 0 and h5.keys() == [] and 'items' in repr(h5)
    assert not hasattr(h5, 'missing')
    h5['a'] = 1
    assert copy.copy(h5)['a'] == 1 and pickle.loads(pickle.dumps(h5))['a'] == 1
    assert {'a', 'to_dict', 'from_dict', 'keys'} <= set(dir(h5))
    with pytest.raises(ValueError):
        lazyh5(filename, readonly=True, erase_existing=True)
    assert filename.exists()
    assert 'FileNotFoundError' in repr(lazyh5(tmp_path / 'missing.h5', readonly=True)) # repr does not raise
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path)) # (used by expanduser on Windows)
    home = lazyh5('~/home.h5') # '~' is expanded consistently
    home['a'] = 1
    assert home.keys() == ['a'] and home['a'] == 1 and (tmp_path / 'home.h5').exists()
