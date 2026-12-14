from air65 import crsf


# reference: the bit packer and CRC from Drone-Tornado/sendCLRS_Packet.py, copied as they are
def ref_pack(channels):
    buf = bytearray(22)
    bitbuf = bits = idx = 0
    for ch in channels:
        bitbuf |= (ch & 0x7FF) << bits
        bits += 11
        while bits >= 8:
            buf[idx] = bitbuf & 0xFF
            bitbuf >>= 8
            bits -= 8
            idx += 1
    return bytes(buf)


def ref_crc8(data, poly=0xD5):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def ref_packet(channels_us):
    chans = [crsf.us_to_crsf(v) for v in channels_us]
    frame = bytearray([0xC8, 22 + 2, 0x16]) + ref_pack(chans)
    frame.append(ref_crc8(frame[2:]))
    return bytes(frame)


def test_rc_frame_matches_drone_tornado_script():
    for chans in ([1500, 1500, 1500, 1000, 2000] + [1000] * 11,
                  [988, 2012, 1234, 1777, 1000] + [1500] * 11):
        assert crsf.rc_frame(chans) == ref_packet(chans)


def test_pack_unpack_roundtrip():
    vals = [172, 1811, 992, 0, 2047, 1, 1000, 1500, 300, 400, 500, 600, 700, 800, 900, 1100]
    assert crsf.unpack_channels(crsf.pack_channels(vals)) == vals


def test_crc_table_matches_bitwise():
    data = bytes(range(60))
    assert crsf.crc8(data) == ref_crc8(data)


def test_us_scaling_ends():
    assert crsf.us_to_crsf(988) == 172
    assert crsf.us_to_crsf(2012) == 1811
    assert crsf.us_to_crsf(5000) == 1811
    assert abs(crsf.crsf_to_us(crsf.us_to_crsf(1500)) - 1500) < 1


def test_parser_finds_frames_in_noise_and_splits():
    bat = crsf.build_frame(crsf.TYPE_BATTERY, bytes([0, 37, 0, 12, 0, 1, 44, 80]), addr=0xEA)
    link = crsf.build_frame(crsf.TYPE_LINK_STATS, bytes([60, 62, 100, 9, 0, 5, 2, 70, 98, 0xFB]), addr=0xEA)
    stream = b"\x00\xff\xc8\x99" + bat + b"\x13\x37" + link
    p = crsf.FrameParser()
    got = p.feed(stream[:7]) + p.feed(stream[7:20]) + p.feed(stream[20:])
    assert [t for t, _ in got] == [crsf.TYPE_BATTERY, crsf.TYPE_LINK_STATS]
    b = crsf.decode(*got[0])
    assert (b.volts, b.amps, b.mah, b.percent) == (3.7, 1.2, 300, 80)
    l = crsf.decode(*got[1])
    assert (l.up_rssi1_dbm, l.up_lq, l.up_snr, l.down_lq, l.down_snr) == (-60, 100, 9, 98, -5)


def test_parser_rejects_bad_crc():
    f = bytearray(crsf.build_frame(crsf.TYPE_BATTERY, bytes(8), addr=0xEA))
    f[-1] ^= 0xFF
    p = crsf.FrameParser()
    assert p.feed(bytes(f)) == []
    assert p.bad_crc == 1
