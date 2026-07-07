"""
voltonc_fixed.py

A corrected parser for .vol files from the Kolkata Doppler Weather Radar.

These files use the Rainbow5 format (Gematronik / Leonardo radars, common
across IMD's radar network). The original voltonc.py guessed at the file's
structure instead of reading it -- this version reads the real structure
straight out of the file's own XML header and BLOB metadata, so nothing is
assumed or guessed.

Fixes compared to the original voltonc.py:
  1. Decompression: Rainbow5 "qt" compression is Qt's qCompress format -- a
     4-byte big-endian length prefix followed by a plain zlib stream. The
     original code fed the 4-byte prefix INTO zlib, which always failed, and
     silently fell back to using the still-compressed bytes as if they were
     real data. This version strips the prefix first, so decompression
     actually succeeds.
  2. Shape: rays/bins are read from each <rawdata> tag (e.g. rays="658"
     bins="1000") instead of guessed from a short list of common shapes.
  3. dBZ decoding: uses the file's own linear scale (min/max/depth from the
     <rawdata> tag) instead of a generic hardcoded formula.
  4. Elevation angle: read per-slice from <posangle>, instead of a hardcoded
     0.5 degrees for every sweep.
  5. Azimuth angles: read the real per-ray angle from the "startangle" BLOB
     instead of assuming perfectly even 0-360 degree spacing (the antenna
     doesn't rotate at perfectly constant speed).
  6. Radar location: reads real lat/lon/altitude from <sensorinfo> instead
     of a hardcoded approximate location, and the antenna altitude is now
     actually used.
  7. Beam height: uses the standard 4/3-effective-Earth-radius formula
     (accounts for how the atmosphere bends the radar beam), instead of a
     partial formula that ignored this and ignored the radar's own altitude.
"""

import re
import zlib
import numpy as np
import xarray as xr
import xml.etree.ElementTree as ET
from datetime import datetime
import os

EARTH_RADIUS_KM = 6371.0
EFFECTIVE_RADIUS_FACTOR = 4.0 / 3.0  # standard atmospheric refraction correction


class RadarVolumeProcessor:

    def __init__(self, max_range_km=250):
        self.max_range_km = max_range_km
        # Fallback only -- real values are read from each file's <sensorinfo>
        self.radar_lat = 22.5705
        self.radar_lon = 88.3530
        self.radar_alt_m = 74.0

    # ------------------------------------------------------------------
    # File parsing
    # ------------------------------------------------------------------

    def parse_vol_file(self, filepath):
        with open(filepath, 'rb') as f:
            content = f.read()

        marker = b'<!-- END XML -->'
        xml_end_pos = content.find(marker)
        if xml_end_pos == -1:
            raise ValueError(f"{filepath}: could not find XML header end marker")

        xml_content = content[:xml_end_pos].decode('latin-1')
        root = ET.fromstring(xml_content)

        binary_start = xml_end_pos + len(marker)
        binary_content = content[binary_start:]
        blobs = self._parse_blobs(binary_content)

        return root, blobs

    def _parse_blobs(self, binary_content):
        """Extract every <BLOB ...>...</BLOB> section and decompress it."""
        blobs = {}
        text = binary_content.decode('latin-1')
        pattern = re.compile(r'<BLOB blobid="(\d+)" size="(\d+)" compression="([^"]*)"[^>]*>')

        for match in pattern.finditer(text):
            blobid = int(match.group(1))
            compression = match.group(3)

            data_start = match.end()
            while binary_content[data_start] in (10, 13, 32, 9):
                data_start += 1
            data_end = binary_content.find(b'</BLOB>', data_start)
            raw = binary_content[data_start:data_end]

            if compression == 'qt':
                # Qt's qCompress format: first 4 bytes = uncompressed size
                # (big-endian uint32), then a normal zlib stream.
                data = zlib.decompress(raw[4:])
            else:
                data = raw

            blobs[blobid] = data

        return blobs

    # ------------------------------------------------------------------
    # Sweep extraction
    # ------------------------------------------------------------------

    def _infer_datatype(self, filepath):
        name = os.path.basename(filepath)
        for dtype in ('dBZ', 'V', 'W'):
            if dtype in name:
                return dtype
        return 'dBZ'

    def process_vol_file(self, filepath):
        """Parse one .vol file into a list of sweep dicts (one per elevation)."""
        root, blobs = self.parse_vol_file(filepath)
        datatype = self._infer_datatype(filepath)

        sensorinfo = root.find('sensorinfo')
        if sensorinfo is not None:
            radar_lat = float(sensorinfo.find('lat').text)
            radar_lon = float(sensorinfo.find('lon').text)
            radar_alt_m = float(sensorinfo.find('alt').text)
        else:
            radar_lat, radar_lon, radar_alt_m = self.radar_lat, self.radar_lon, self.radar_alt_m

        scan = root.find('scan')

        # Some fields (like rangesamp) are only declared once, in the shared
        # <pargroup>, and individual <slice> blocks don't always repeat them.
        # Use the pargroup's value as the fallback default for any slice that
        # doesn't override it.
        pargroup = scan.find('pargroup')
        default_rangestep_el = pargroup.find('rangestep') if pargroup is not None else None
        default_rangesamp_el = pargroup.find('rangesamp') if pargroup is not None else None
        default_step_km = float(default_rangestep_el.text) if default_rangestep_el is not None else None
        default_samp = int(default_rangesamp_el.text) if default_rangesamp_el is not None else 1

        sweeps = []

        for slice_el in scan.findall('slice'):
            posangle_el = slice_el.find('posangle')
            elevation_deg = float(posangle_el.text) if posangle_el is not None else 0.5

            slicedata = slice_el.find('slicedata')
            if slicedata is None:
                continue

            rayinfo = slicedata.find('rayinfo')
            rawdata = slicedata.find(f"rawdata[@type='{datatype}']")
            if rawdata is None:
                rawdata = slicedata.find('rawdata')
            if rayinfo is None or rawdata is None:
                continue

            rays = int(rawdata.get('rays'))
            bins = int(rawdata.get('bins'))
            depth = int(rawdata.get('depth'))
            vmin = float(rawdata.get('min'))
            vmax = float(rawdata.get('max'))
            rawdata_blobid = int(rawdata.get('blobid'))
            rayinfo_blobid = int(rayinfo.get('blobid'))
            rayinfo_depth = int(rayinfo.get('depth'))

            raw_bytes = blobs[rawdata_blobid]
            raw_values = np.frombuffer(raw_bytes, dtype=np.uint8)[:rays * bins]
            raw_values = raw_values.reshape(rays, bins).astype(np.float32)

            # Real linear decode using THIS file's own calibration scale.
            max_code = (2 ** depth) - 1
            physical = vmin + raw_values * (vmax - vmin) / max_code
            physical[raw_values == 0] = np.nan  # 0 = "no data" in Rainbow5

            # Real per-ray azimuth angle from the rayinfo BLOB.
            angle_dtype = np.uint16 if rayinfo_depth == 16 else np.uint8
            angle_max = float((2 ** rayinfo_depth) - 1)
            angle_raw = np.frombuffer(blobs[rayinfo_blobid], dtype=angle_dtype)[:rays]
            azimuths_deg = angle_raw.astype(np.float32) * 360.0 / (angle_max + 1)

            rangestep_el = slice_el.find('rangestep')
            rangesamp_el = slice_el.find('rangesamp')
            if rangestep_el is not None:
                step_km = float(rangestep_el.text)
            elif default_step_km is not None:
                step_km = default_step_km
            else:
                step_km = self.max_range_km / bins
            samp = int(rangesamp_el.text) if rangesamp_el is not None else default_samp
            gate_km = step_km / samp if samp else step_km
            ranges_km = (np.arange(bins) + 0.5) * gate_km

            sweeps.append({
                'variable': datatype,
                'elevation_deg': elevation_deg,
                'azimuths_deg': azimuths_deg,
                'ranges_km': ranges_km,
                'data': physical,
                'radar_lat': radar_lat,
                'radar_lon': radar_lon,
                'radar_alt_m': radar_alt_m,
            })

        return sweeps

    # ------------------------------------------------------------------
    # Geolocation
    # ------------------------------------------------------------------

    def calculate_coordinates(self, sweep):
        """
        Convert a sweep's (azimuth, range) grid into (lat, lon, height).
        Uses the standard radar beam-height equation with the 4/3-effective-
        Earth-radius correction for atmospheric refraction, and adds the
        radar antenna's real altitude above sea level.
        """
        elevation_rad = np.radians(sweep['elevation_deg'])
        az_rad = np.radians(sweep['azimuths_deg'])[:, None]     # (rays, 1)
        r_km = sweep['ranges_km'][None, :]                       # (1, bins)

        ke_ae = EFFECTIVE_RADIUS_FACTOR * EARTH_RADIUS_KM

        # Height above the radar (km), then above mean sea level.
        h_above_radar_km = np.sqrt(r_km**2 + ke_ae**2 + 2 * r_km * ke_ae * np.sin(elevation_rad)) - ke_ae
        height_km = h_above_radar_km + sweep['radar_alt_m'] / 1000.0

        # Great-circle ground distance corresponding to that slant range.
        ground_range_km = ke_ae * np.arcsin(r_km * np.cos(elevation_rad) / (ke_ae + h_above_radar_km))

        lat_rad = np.radians(sweep['radar_lat'])
        lon_rad = np.radians(sweep['radar_lon'])
        angular_dist = ground_range_km / EARTH_RADIUS_KM

        lat_new = np.arcsin(
            np.sin(lat_rad) * np.cos(angular_dist) +
            np.cos(lat_rad) * np.sin(angular_dist) * np.cos(az_rad)
        )
        lon_new = lon_rad + np.arctan2(
            np.sin(az_rad) * np.sin(angular_dist) * np.cos(lat_rad),
            np.cos(angular_dist) - np.sin(lat_rad) * np.sin(lat_new)
        )

        # height_km only varies with range (not azimuth) -- broadcast it to
        # the full (rays, bins) grid so it matches latitude/longitude shape.
        height_km = np.broadcast_to(height_km, lat_new.shape)

        return np.degrees(lat_new), np.degrees(lon_new), height_km

    # ------------------------------------------------------------------
    # NetCDF output
    # ------------------------------------------------------------------

    def process_vol_files(self, vol_files):
        all_sweeps = []
        for vol_file in vol_files:
            print(f"Processing {vol_file}...")
            sweeps = self.process_vol_file(vol_file)
            print(f"  Found {len(sweeps)} sweep(s): "
                  f"{[s['elevation_deg'] for s in sweeps]} degrees elevation")
            all_sweeps.extend(sweeps)

        if not all_sweeps:
            raise ValueError("No valid radar data found in any file")

        return self.create_netcdf_dataset(all_sweeps)

    def create_netcdf_dataset(self, sweeps):
        datasets = []
        for i, sweep in enumerate(sweeps):
            lats, lons, heights = self.calculate_coordinates(sweep)
            rays, bins = sweep['data'].shape

            ds = xr.Dataset({
                'reflectivity': (['azimuth', 'range'], sweep['data']),
                'latitude': (['azimuth', 'range'], lats),
                'longitude': (['azimuth', 'range'], lons),
                'height': (['azimuth', 'range'], heights),
            }, coords={
                'azimuth': np.arange(rays),
                'range': sweep['ranges_km'],
                'elevation': sweep['elevation_deg'],
                'sweep_number': i,
                'azimuth_angle': (['azimuth'], sweep['azimuths_deg']),
            })
            datasets.append(ds)

        combined_ds = datasets[0] if len(datasets) == 1 else xr.concat(datasets, dim='sweep_number')

        combined_ds.attrs.update({
            'title': 'Weather Radar Data - Kolkata',
            'institution': 'India Meteorological Department',
            'source': 'Doppler Weather Radar (Rainbow5 format)',
            'radar_latitude': sweeps[0]['radar_lat'],
            'radar_longitude': sweeps[0]['radar_lon'],
            'radar_altitude_m': sweeps[0]['radar_alt_m'],
            'max_range_km': self.max_range_km,
            'created': datetime.now().isoformat()
        })

        combined_ds['reflectivity'].attrs.update({
            'long_name': 'Radar Reflectivity', 'units': 'dBZ'
        })
        combined_ds['latitude'].attrs.update({'units': 'degrees_north'})
        combined_ds['longitude'].attrs.update({'units': 'degrees_east'})
        combined_ds['height'].attrs.update({'long_name': 'Height above mean sea level', 'units': 'km'})

        return combined_ds


def main():
    processor = RadarVolumeProcessor()
    all_files = [f for f in os.listdir('.') if f.endswith('.vol')]
    # Only dBZ files feed rainfall estimation. V (velocity) and W (spectrum
    # width) files use a different bin count and a different physical
    # quantity -- mixing them into the same "reflectivity" grid corrupts
    # both (this caused the huge, wrong lat/lon spread from the earlier
    # combined run). If you need V/W later for clutter filtering, process
    # them as their own separate NetCDF files, not merged with dBZ.
    vol_files = [f for f in all_files if 'dBZ' in f]
    skipped = [f for f in all_files if 'dBZ' not in f]

    if not vol_files:
        print("No dBZ .vol files found in current directory")
        return
    if skipped:
        print(f"Skipping non-dBZ files (not used for rainfall): {skipped}")

    print(f"Found {len(vol_files)} dBZ vol file(s): {vol_files}")
    dataset = processor.process_vol_files(vol_files)

    output_file = 'radar_fixed_output.nc'
    dataset.to_netcdf(output_file)
    print(f"\nSaved to {output_file}")

    valid = dataset.reflectivity.values[~np.isnan(dataset.reflectivity.values)]
    print(f"\n=== FIXED OUTPUT SUMMARY ===")
    print(f"Dimensions: {dict(dataset.sizes)}")
    print(f"Elevation angles present: {np.unique(dataset.elevation.values)}")
    print(f"Latitude range:  {float(dataset.latitude.min()):.4f} to {float(dataset.latitude.max()):.4f}")
    print(f"Longitude range: {float(dataset.longitude.min()):.4f} to {float(dataset.longitude.max()):.4f}")
    print(f"Height range (km): {float(dataset.height.min()):.3f} to {float(dataset.height.max()):.3f}")
    if len(valid):
        print(f"Reflectivity range: {valid.min():.1f} to {valid.max():.1f} dBZ (valid gates: {len(valid)})")


if __name__ == "__main__":
    main()
