"""Export genuine, verified Point 3 geometry without modifying the study source.

Run with the existing Colab evaluation Python, passing --source and --study-root.
All files go into a separate qualitative output directory. Existing checkpoints
are read-only. Inference/evaluation are delegated to the identical study worker;
the added callbacks serialize already evaluated points using a private RNG.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

MAX_POINTS = 1000000


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hypothesis', choices=['H1', 'H2', 'H3'], required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    case = read(Path(__file__).with_name('cases.json'))[args.hypothesis]
    SCENE = case['scene']
    CONDITIONS = ['no_intervention', case['scalar'], case['condition']]
    if args.prepared is None:
        args.prepared = Path('/content/point3_qualitative') / case['output_folder']
    selection = read(args.study_root / args.hypothesis / 'selection.json')
    chosen = selection[args.hypothesis]
    if isinstance(chosen, dict): chosen = chosen[case['anchor']]
    assert chosen == case['condition'] and selection['global_scalar'] == case['scalar']
    original = args.study_root / args.hypothesis / 'scenes' / case['scene_key']
    study = args.source / 'experiments/point3/shared54'
    sys.path[:0] = [str(study), str(study.parent), str(args.source)]
    from run import code_hash
    from prepare import prepare, masks, validate_prepared
    original_request = read(original / 'request.json')
    assert original_request['row']['scene'] == SCENE
    assert original_request['row']['split'] == case['split']
    assert set(CONDITIONS) == set(original_request['conditions'])
    CONDITIONS = list(original_request['conditions'])
    assert code_hash() == original_request['source_sha256'], 'Active study source changed'
    assert not args.output.resolve().is_relative_to(args.study_root.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    request = {**original_request, 'prepared': str(args.prepared), 'saved': str(args.output),
               'conditions': CONDITIONS, 'reference_check': False, 'reference_only': False,
               'mask_role': 'read', 'mask_deadline': time.time() + 2400}
    write(args.output / 'request.json', request)
    write(args.output / 'export_status.json', {'status': 'preparing', 'scene': SCENE})
    manifest = prepare(request)
    original_manifest = read(original / 'input_manifest.json')
    for field in ['input_key', 'views', 'files']:
        assert manifest[field] == original_manifest[field], f'Changed input: {field}'
    masks(request)
    mask_record = read(args.output / 'mask_validation.json')
    assert mask_record['mask_sha256_by_file'] == read(original / 'mask_validation.json')['mask_sha256_by_file']
    assert mask_record['nonempty_views'] >= 2
    write(args.output / 'export_status.json', {'status': 'prepared', 'scene': SCENE, 'views': len(manifest['views'])})
    print('VISUAL_PREPARED: same images, depth, validity maps, and SAM masks as saved results', flush=True)
    if args.prepare_only:
        return

    import numpy as np
    import worker
    from fast_eval import compare_results
    from full_dataset import METRICS
    from PIL import Image, ImageDraw
    geometry = args.output / 'geometry'
    geometry.mkdir(exist_ok=True)
    base_install = worker.install
    base_checkpoint = worker.save_checkpoint

    def sample_cloud(points, colors, destination, **extra):
        points, colors = np.asarray(points), np.asarray(colors)
        assert points.ndim == 2 and points.shape[1] == 3 and len(points) == len(colors)
        assert np.isfinite(points).all()
        if np.issubdtype(colors.dtype, np.floating):
            colors = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
        if len(points) > MAX_POINTS:
            indices = np.sort(np.random.default_rng(1729).choice(len(points), MAX_POINTS, replace=False))
        else:
            indices = np.arange(len(points))
        np.savez_compressed(destination, points=points[indices].astype(np.float32),
                            colors=colors[indices, :3].astype(np.uint8),
                            total_points=np.asarray(len(points)), sample_indices=indices, **extra)

    def install(module, directory):
        base_install(module, directory)
        evaluated = module._run_alignment_and_eval_worker

        def capture_gt(points, colors, output_path, cameras=None, **kwargs):
            camera_matrices = np.array([c['cam_to_world'] for c in cameras]) if cameras else np.empty((0, 4, 4))
            sample_cloud(points, colors, geometry / 'ground_truth.npz', cameras=camera_matrices)
        module.pointcloud_to_glb = capture_gt

        def evaluate_and_capture(*positional, **kwargs):
            prediction = positional[2]
            image_paths = positional[3]
            folder = Path(positional[4])
            arm = positional[8]
            condition = folder.parent.name.rsplit('_', 1)[0]
            if condition.startswith('reference_'):
                raise ValueError('Qualitative export must use the verified cached path')
            vmasks = kwargs.get('validity_masks_by_path') or {}

            def capture_aligned(gt_points, aligned_points, ignored_path, **ignored):
                # Same view/pixel order and validity conditions as get_pred_points_masked.
                torch = module.torch
                depth = prediction['depth_map'].cpu().squeeze(0).squeeze(-1).numpy()
                conf = (torch.sigmoid(torch.log(prediction['depth_conf'].cpu())) * 2 - 1 + 1e-8).squeeze(0).numpy()
                images = prediction['images'].cpu().squeeze(0).permute(0, 2, 3, 1).numpy()
                assert images.shape[:3] == depth.shape
                chunks = []
                for index, path in enumerate(image_paths):
                    keep = (depth[index] > 1e-4) & np.isfinite(depth[index]) & (conf[index] > 1e-5)
                    validity = vmasks.get(os.path.normpath(path))
                    if validity is not None:
                        keep &= module._resize_mask_nearest(validity, *depth.shape[1:])
                    chunks.append(images[index][keep])
                rgb = np.concatenate(chunks)
                assert len(rgb) == len(aligned_points), 'Point/color ordering mismatch'
                sample_cloud(aligned_points, rgb, geometry / f'{condition}_{arm}.npz')
                if not (geometry / 'camera_views.json').exists():
                    samples = positional[1]
                    rr, tt = np.asarray(samples[0]['R_ref']), np.asarray(samples[0]['t_ref'])
                    world_to_ref = np.eye(4); world_to_ref[:3, :3] = rr; world_to_ref[:3, 3] = tt
                    flip = np.diag([1., -1., -1., 1.])
                    camera_info = []
                    contact = Image.new('RGB', (4 * 240, 3 * 190), 'white')
                    draw = ImageDraw.Draw(contact)
                    for index, sample in enumerate(samples):
                        ext = np.vstack([sample['extrinsic'], [0, 0, 0, 1]])
                        camera_info.append({'index': index, 'image': Path(sample['image_path']).name,
                                            'cam_to_world': (flip @ world_to_ref @ np.linalg.inv(ext)).tolist()})
                        if index < 12:
                            im = Image.open(sample['image_path']).convert('RGB'); im.thumbnail((240, 160))
                            x, y = index % 4 * 240, index // 4 * 190
                            contact.paste(im, (x, y)); draw.text((x + 5, y + 163), f'Input view {index}', fill='black')
                    write(geometry / 'camera_views.json', camera_info)
                    contact.save(geometry / 'input_contact_sheet.jpg')
                    for index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
                        if index < len(samples):
                            im = Image.open(samples[index]['image_path']).convert('RGB')
                            im.thumbnail((1600, 1600)); im.save(geometry / f'input_view_{index:02d}.jpg', quality=94)
                print(f'VISUAL_SAVED {condition}/{arm}: {len(aligned_points)} real evaluated points', flush=True)

            module.save_aligned_combined_glb = capture_aligned
            return evaluated(*positional, **kwargs)
        module._run_alignment_and_eval_worker = evaluate_and_capture

    def verified_checkpoint(folder, checkpoint, job, keep_visuals):
        with zipfile.ZipFile(original / (job['condition'] + '.zip')) as archive:
            expected = {name: json.loads(archive.read(name)) for name in
                        [METRICS, 'base_evaluation.json', 'inter_evaluation.json']}
        compare_results(expected[METRICS], read(Path(folder) / METRICS),
                        expected['inter_evaluation.json'], read(Path(folder) / 'inter_evaluation.json'))
        assert expected['base_evaluation.json']['prediction_sha256'] == read(Path(folder) / 'base_evaluation.json')['prediction_sha256']
        assert (geometry / (job['condition'] + '_inter.npz')).is_file()
        write(geometry / (job['condition'] + '_verification.json'),
              {'status': 'passed', 'prediction_hashes_exact': True, 'metrics_match': True,
               'source_checkpoint': str(original / (job['condition'] + '.zip')),
               'identity': job, 'condition': job['condition']})
        print('VISUAL_VERIFIED', job['condition'], flush=True)
        return base_checkpoint(folder, checkpoint, job, keep_visuals)

    worker.install = install
    worker.save_checkpoint = verified_checkpoint
    write(args.output / 'export_status.json', {'status': 'running', 'scene': SCENE})
    worker.run_scene(request)
    assert code_hash() == request['source_sha256'], 'Source was modified'
    for condition in CONDITIONS:
        assert read(geometry / (condition + '_verification.json'))['status'] == 'passed'
    actual = read(args.output / 'results.json')
    for name, score_key in [('no_intervention', 'baseline'), (case['scalar'], 'scalar'), (case['condition'], args.hypothesis)]:
        assert abs(actual['conditions'][name]['CD_norm'] - case['scores'][score_key]) < 1e-8
    write(geometry / 'comparison_case.json', case)
    archive_path = args.output / 'verified_geometry.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_STORED) as archive:
        for file in sorted(geometry.iterdir()):
            if file.is_file():
                archive.write(file, file.name)
        archive.write(args.output / 'results.json', 'results.json')
        archive.write(args.output / 'mask_validation.json', 'mask_validation.json')
    write(args.output / 'export_status.json', {'status': 'complete', 'scene': SCENE, 'conditions': CONDITIONS,
                                             'views': len(manifest['views']), 'geometry_archive': archive_path.name})
    print('VISUAL_EXPORT_COMPLETE', archive_path, flush=True)


if __name__ == '__main__':
    main()
