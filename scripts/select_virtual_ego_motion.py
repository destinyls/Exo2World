#!/usr/bin/env python3
"""Select moving Virtual ego trajectories and optionally extract their OCC subset."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import zipfile


def trajectory_metrics(frames: list[dict]) -> dict:
    if len(frames) < 2:
        raise ValueError('At least two ego poses are required')
    timestamps = [frame['timestamp'] for frame in frames]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('Ego pose timestamps must increase strictly')
    positions, yaw = [], []
    for frame in frames:
        point = frame['translation']
        if len(point) != 3 or not all(math.isfinite(value) for value in point):
            raise ValueError('Invalid ego translation')
        quaternion = frame['rotation']
        if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
            raise ValueError('Invalid ego quaternion')
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm < 1e-10:
            raise ValueError('Zero ego quaternion')
        w, x, y, z = [value / norm for value in quaternion]
        angle = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        if yaw:
            angle = yaw[-1] + math.atan2(math.sin(angle-yaw[-1]), math.cos(angle-yaw[-1]))
        yaw.append(angle)
        positions.append(point)
    distances = [math.dist(a[:2], b[:2]) for a, b in zip(positions, positions[1:])]
    duration = (timestamps[-1] - timestamps[0]) / 1e6
    return {
        'pose_channel': 'LIDAR_TOP', 'timestamp_unit': 'microseconds',
        'coordinate_frame': 'source ego2global; planar distance in meters',
        'quaternion_order': 'wxyz', 'frames': len(frames), 'duration_s': duration,
        'path_length_m': sum(distances), 'net_displacement_m': math.dist(positions[0][:2], positions[-1][:2]),
        'mean_speed_mps': sum(distances) / duration, 'max_frame_displacement_m': max(distances),
        'yaw_net_deg': math.degrees(yaw[-1]-yaw[0]),
        'yaw_total_deg': math.degrees(sum(abs(b-a) for a, b in zip(yaw, yaw[1:]))),
        'moving_interval_fraction': sum(distance > .01 for distance in distances) / len(distances),
        'trajectory': [
            {'sample_token': frame['sample_token'], 'ego_pose_token': frame['ego_pose_token'],
             't_s': (timestamp-timestamps[0])/1e6, 'translation': point,
             'relative_xy_m': [point[0]-positions[0][0], point[1]-positions[0][1]],
             'rotation_wxyz': frame['rotation'], 'yaw_change_deg': math.degrees(angle-yaw[0])}
            for frame, timestamp, point, angle in zip(frames, timestamps, positions, yaw)
        ]}


def collect(metadata: Path) -> list[dict]:
    def read(name):
        return json.loads((metadata / (name + '.json')).read_text())
    split = read('split')
    allowed = set(split['train']) | set(split['val'])
    scenes = sorted((row for row in read('scene') if row['name'] in allowed), key=lambda row: row['name'])
    samples = {row['token']: row for row in read('sample')}
    data = {row['token']: row for row in read('sample_data')}
    poses = {row['token']: row for row in read('ego_pose')}
    rows = []
    # Match nuscenes_api_index's sorted train+val scene ordering exactly.
    for index, scene in enumerate(scenes):
        frames, seen = [], set()
        token = scene['first_sample_token']
        while token:
            if token in seen:
                raise ValueError('Repeated sample token in scene chain')
            seen.add(token)
            sample = samples[token]
            if sample['scene_token'] != scene['token']:
                raise ValueError('Sample belongs to a different scene')
            lidar = data[sample['data']['LIDAR_TOP']]
            if lidar['sample_token'] != token:
                raise ValueError('LIDAR sample mismatch')
            pose = poses[lidar['ego_pose_token']]
            if pose['timestamp'] != lidar['timestamp']:
                raise ValueError('Pose timestamp mismatch')
            for camera in ('CAM_FRONT', 'CAM_RIGHT', 'CAM_BACK', 'CAM_LEFT'):
                camera_row = data[sample['data'][camera]]
                if camera_row['sample_token'] != token or camera_row['ego_pose_token'] != pose['token']:
                    raise ValueError('Unsynchronized camera ego poses')
            frames.append(dict(pose, sample_token=token, ego_pose_token=pose['token']))
            token = sample.get('next') or ''
        if len(frames) != 81:
            raise ValueError(f'Expected 81 frames: {scene["name"]}')
        rows.append({'scene_name': scene['name'], 'scene_token': scene['token'],
                     'renderer_scene_index': index, 'sample_tokens': [frame['sample_token'] for frame in frames],
                     'ego_motion': trajectory_metrics(frames)})
    return rows


def select(rows: list[dict]) -> dict:
    moving = [row for row in rows if row['ego_motion']['path_length_m'] > 5
              and row['ego_motion']['moving_interval_fraction'] > .5]
    groups = [
        ('near_straight', [row for row in moving if abs(row['ego_motion']['yaw_net_deg']) < 10],
         lambda row: row['ego_motion']['path_length_m']),
        ('positive_yaw_turn', [row for row in moving if row['ego_motion']['yaw_net_deg'] > 20],
         lambda row: row['ego_motion']['yaw_net_deg']),
        ('negative_yaw_turn', [row for row in moving if row['ego_motion']['yaw_net_deg'] < -20],
         lambda row: -row['ego_motion']['yaw_net_deg'])]
    selected = []
    for role, candidates, score in groups:
        if not candidates:
            raise ValueError(f'No actual moving ego candidate for {role}')
        selected.append(dict(max(candidates, key=score), motion_case=role))
    return {'schema_version': 1, 'scene_count': len(selected), 'sample_count': 81*len(selected),
            'candidate_count': len(rows), 'moving_candidate_count': len(moving),
            'selection_policy': {'min_path_m_exclusive': 5, 'min_moving_interval_fraction_exclusive': .5,
                                 'moving_interval_min_distance_m_exclusive': .01,
                                 'near_straight_max_abs_yaw_deg_exclusive': 10,
                                 'turn_min_abs_yaw_deg_exclusive': 20},
            'scenes': selected}


def extract_subset(source: Path, destination: Path, selection: dict):
    staging = destination.with_name(destination.name + '.staging')
    if destination.exists() or staging.exists():
        raise FileExistsError('Refusing to replace an existing subset')
    members = [f'gts/{scene["scene_name"]}/{token}/labels.npz'
               for scene in selection['scenes'] for token in scene['sample_tokens']]
    with zipfile.ZipFile(source / 'gts.zip') as archive:
        names = set(archive.namelist())
        if any(member not in names for member in members):
            raise FileNotFoundError('Selected ego-moving scene lacks OCC labels')
        subset = staging / 'source_subset'
        subset.mkdir(parents=True)
        for member in members:
            archive.extract(member, subset)
    with zipfile.ZipFile(source / 'v1.0-trainval.zip') as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe metadata archive path')
            archive.extract(member, subset)
    blank = subset / 'samples/_virtual_blank/1920x1080.png'
    blank.parent.mkdir(parents=True)
    shutil.copy2(source / 'samples/_virtual_blank/1920x1080.png', blank)
    manifest = dict(selection, source_root=str(source), occ_archive=str(source / 'gts.zip'),
                    metadata_archive=str(source / 'v1.0-trainval.zip'))
    (staging / 'pilot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    staging.rename(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--subset-output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.source_root) != bool(args.subset_output):
        parser.error('--source-root and --subset-output must be provided together')
    selection = select(collect(args.metadata_dir))
    if args.source_root:
        extract_subset(args.source_root, args.subset_output, selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selection, indent=2) + '\n')
    print(json.dumps({'moving_candidates': selection['moving_candidate_count'], 'selected': [
        {'scene': row['scene_name'], 'index': row['renderer_scene_index'], 'case': row['motion_case'],
         'path_m': row['ego_motion']['path_length_m'], 'yaw_deg': row['ego_motion']['yaw_net_deg']}
        for row in selection['scenes']]}))


if __name__ == '__main__':
    main()
