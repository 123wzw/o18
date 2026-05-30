#!/usr/bin/env python3
import sys
import os
import argparse
import yaml
import numpy as np
import cv2

import torch
import torch.nn as nn

from src.nerf import NeRFTrainer
from src.inference import TensorRTInferenceEngine
from src.defect_detection import DefectDetector
from src.camera import CameraArray, DummyCameraArray
from src.acceleration import RealTimeDefectPipeline, OptimizedInferencePipeline, ImagePreprocessor


def parse_args():
    parser = argparse.ArgumentParser(description='NeRF 工业缺陷检测系统')
    parser.add_argument('--mode', type=str, default='ui',
                        choices=['train', 'infer', 'ui', 'demo', 'benchmark', 'fast_demo',
                                 'multitask_train', 'self_supervised_pretrain', 'multi_class_demo'],
                        help='运行模式: train(训练), infer(推理), ui(界面), demo(演示), benchmark(性能测试), '
                             'fast_demo(加速版演示), multitask_train(多任务训练), '
                             'self_supervised_pretrain(自监督预训练), multi_class_demo(多类别检测演示)')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--data', type=str, default=None,
                        help='数据目录')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='检查点路径')
    return parser.parse_args()


def train_mode(config_path: str, data_dir: str = None):
    print("=" * 50)
    print("NeRF 三维重建训练模式")
    print("=" * 50)
    
    trainer = NeRFTrainer(config_path)
    
    if data_dir and os.path.exists(data_dir):
        print(f"从 {data_dir} 加载训练数据...")
        
        images = np.load(os.path.join(data_dir, 'images.npy'))
        poses = np.load(os.path.join(data_dir, 'poses.npy'))
        focal = float(np.load(os.path.join(data_dir, 'focal.npy')))
        
        print(f"训练数据: {images.shape[0]} 张图像, 形状: {images.shape[1:3]}")
        
        trainer.train(images, poses, focal)
    else:
        print("未提供有效数据目录，使用模拟数据演示训练流程...")
        
        num_images = 10
        H, W = 400, 400
        images = np.random.rand(num_images, H, W, 3).astype(np.float32)
        poses = np.stack([
            np.eye(4, dtype=np.float32) for _ in range(num_images)
        ])
        focal = 500.0
        
        print(f"模拟数据: {num_images} 张图像")
        trainer.train(images, poses, focal)


def inference_mode(config_path: str, checkpoint_path: str = None):
    print("=" * 50)
    print("TensorRT 推理模式")
    print("=" * 50)
    
    from src.nerf.model import NeRF, NeRFRenderer
    import torch
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    nerf_coarse = NeRF(hidden_dim=256, num_layers=8).to(device)
    nerf_fine = NeRF(hidden_dim=256, num_layers=8).to(device)
    renderer = NeRFRenderer(nerf_coarse, nerf_fine).to(device)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        nerf_coarse.load_state_dict(checkpoint['nerf_coarse_state_dict'])
        nerf_fine.load_state_dict(checkpoint['nerf_fine_state_dict'])
        print("模型权重已加载")
    
    renderer.eval()
    
    if config['tensorrt']['enable']:
        print("构建 TensorRT 引擎...")
        engine = TensorRTInferenceEngine(
            engine_path=config['tensorrt']['engine_path'],
            fp16=config['tensorrt']['fp16']
        )
        
        dummy_rays_o = torch.randn(4096, 3).to(device)
        dummy_rays_d = torch.randn(4096, 3).to(device)
        
        if not os.path.exists(config['tensorrt']['engine_path']):
            engine.build_engine(
                renderer, (dummy_rays_o, dummy_rays_d),
                save_path=config['tensorrt']['engine_path']
            )
        
        print("TensorRT 引擎已就绪")
    else:
        print("使用 PyTorch 推理")


def ui_mode(config_path: str):
    print("=" * 50)
    print("启动图形界面模式")
    print("=" * 50)
    
    from src.ui import DefectDetectionUI
    from PyQt5.QtWidgets import QApplication
    import sys
    
    app = QApplication(sys.argv)
    window = DefectDetectionUI(config_path)
    window.show()
    sys.exit(app.exec_())


def demo_mode(config_path: str):
    print("=" * 50)
    print("缺陷检测演示模式")
    print("=" * 50)
    
    print("\n1. 初始化相机阵列...")
    camera = DummyCameraArray(num_cameras=6, width=640, height=480)
    camera.start_all()
    
    print("\n2. 初始化缺陷检测器...")
    detector = DefectDetector(config_path)
    
    print("\n3. 捕获参考图像...")
    frames = camera.get_all_frames()
    
    if frames:
        ref_image = list(frames.values())[0]
        print(f"参考图像形状: {ref_image.shape}")
        
        detector.set_reference_model(ref_image)
        
        print("\n4. 生成带缺陷的测试图像...")
        test_image = ref_image.copy()
        
        cv2.circle(test_image, (300, 200), 30, (50, 50, 50), -1)
        cv2.rectangle(test_image, (400, 300), (450, 340), (30, 30, 30), -1)
        
        print("\n5. 执行缺陷检测...")
        results = detector.detect_defects(test_image)
        
        print(f"\n检测结果:")
        print(f"  缺陷数量: {results['num_defects']}")
        print(f"  综合评分: {results['overall_score']:.4f}")
        
        for defect in results['defect_regions']:
            print(f"  缺陷 #{defect['id']}: 面积={defect['area']}, 严重度={defect['severity']}")
        
        stats = detector.get_statistics(results)
        print(f"\n统计信息:")
        print(f"  总缺陷面积: {stats['total_defect_area']}")
        print(f"  平均缺陷面积: {stats['avg_defect_area']:.2f}")
        
        output_dir = 'output/demo'
        os.makedirs(output_dir, exist_ok=True)
        
        ref_path = os.path.join(output_dir, 'reference.png')
        test_path = os.path.join(output_dir, 'test.png')
        result_path = os.path.join(output_dir, 'result.png')
        
        cv2.imwrite(ref_path, cv2.cvtColor(ref_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(test_path, cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
        
        from src.defect_detection import DefectVisualizer
        visualizer = DefectVisualizer()
        bbox_image = visualizer.draw_bounding_boxes(
            visualizer.create_heatmap_overlay(test_image, results['diff_map']),
            results['defect_regions']
        )
        cv2.imwrite(result_path, cv2.cvtColor(bbox_image, cv2.COLOR_RGB2BGR))
        
        print(f"\n结果已保存到: {output_dir}")
    
    camera.stop_all()
    print("\n演示完成!")


def benchmark_mode(config_path: str):
    print("=" * 60)
    print("性能基准测试 - 传统检测 vs 加速版")
    print("=" * 60)
    
    print("\n1. 初始化相机和检测器...")
    camera = DummyCameraArray(num_cameras=1, width=640, height=480)
    camera.start_all()
    
    frames = camera.get_all_frames()
    ref_image = list(frames.values())[0] if frames else np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    test_image = ref_image.copy()
    cv2.circle(test_image, (300, 200), 30, (50, 50, 50), -1)
    cv2.rectangle(test_image, (400, 300), (450, 340), (30, 30, 30), -1)
    
    print("\n2. 传统检测方法基准测试...")
    detector = DefectDetector(config_path)
    detector.set_reference_model(ref_image)
    
    import time
    times_original = []
    for i in range(10):
        start = time.time()
        results = detector.detect_defects(test_image)
        elapsed = (time.time() - start) * 1000
        times_original.append(elapsed)
    
    print(f"   平均耗时: {np.mean(times_original):.2f} ms")
    print(f"   平均 FPS:  {1000.0 / np.mean(times_original):.2f}")
    
    print("\n3. 加速检测方法基准测试 (预处理 + ROI + 候选提取)...")
    fast_pipeline = RealTimeDefectPipeline(
        target_fps=30,
        use_plenoctree=False,
        use_preprocessing=True,
        device='cpu'
    )
    
    times_fast = []
    for i in range(50):
        start = time.time()
        result = fast_pipeline.process_frame(test_image, ref_image)
        elapsed = (time.time() - start) * 1000
        times_fast.append(elapsed)
    
    print(f"   平均耗时: {np.mean(times_fast):.2f} ms")
    print(f"   平均 FPS:  {1000.0 / np.mean(times_fast):.2f}")
    
    speedup = np.mean(times_original) / np.mean(times_fast)
    print(f"\n4. 性能提升: {speedup:.2f}x 加速")
    
    print("\n5. 预处理模块效果...")
    preprocessor = ImagePreprocessor()
    pre_result = preprocessor.process(test_image)
    stats = preprocessor.get_stats()
    
    print(f"   原始尺寸: {stats['original_size']}")
    print(f"   ROI 尺寸: {stats['roi_size']}")
    print(f"   计算量减少: {stats['reduction_ratio'] * 100:.1f}%")
    print(f"   预处理耗时: {stats['processing_time']:.2f} ms")
    
    output_dir = 'output/benchmark'
    os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(os.path.join(output_dir, 'reference.png'), cv2.cvtColor(ref_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, 'test.png'), cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
    if pre_result['edges'] is not None:
        cv2.imwrite(os.path.join(output_dir, 'edges.png'), pre_result['edges'])
    if pre_result['normalized'] is not None:
        cv2.imwrite(os.path.join(output_dir, 'normalized.png'), cv2.cvtColor(pre_result['normalized'], cv2.COLOR_RGB2BGR))
    
    print(f"\n基准测试结果已保存到: {output_dir}")
    
    camera.stop_all()
    print("\n基准测试完成!")


def fast_demo_mode(config_path: str):
    print("=" * 60)
    print("快速缺陷检测演示 (预处理优化版)")
    print("=" * 60)
    
    print("\n1. 初始化实时检测管线...")
    pipeline = RealTimeDefectPipeline(
        target_fps=30,
        use_plenoctree=False,
        use_preprocessing=True
    )
    
    print("\n2. 生成测试图像...")
    camera = DummyCameraArray(num_cameras=1, width=640, height=480)
    camera.start_all()
    
    frames = camera.get_all_frames()
    ref_image = list(frames.values())[0]
    
    test_image = ref_image.copy()
    for i in range(3):
        x = 150 + i * 150
        y = 150 + (i % 2) * 150
        cv2.circle(test_image, (x, y), 20 + i * 5, (30 + i * 20, 30 + i * 20, 30 + i * 20), -1)
    
    print("\n3. 执行快速检测...")
    result = pipeline.process_frame(test_image, ref_image)
    
    print(f"\n   检测到 {len(result['candidates'])} 个缺陷候选区")
    for i, cand in enumerate(result['candidates']):
        print(f"     候选 {i+1}: 位置 {cand}")
    
    print("\n4. 性能报告:")
    print(pipeline.get_performance_report())
    
    output_dir = 'output/fast_demo'
    os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(os.path.join(output_dir, 'reference.png'), cv2.cvtColor(ref_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, 'test.png'), cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
    
    if 'normalized' in result and result['normalized'] is not None:
        cv2.imwrite(os.path.join(output_dir, 'normalized.png'), cv2.cvtColor(result['normalized'], cv2.COLOR_RGB2BGR))
    if 'edges' in result and result['edges'] is not None:
        cv2.imwrite(os.path.join(output_dir, 'edges.png'), result['edges'])
    
    camera.stop_all()
    print(f"\n结果已保存到: {output_dir}")
    print("\n快速检测演示完成!")


def multi_class_demo_mode(config_path: str):
    print("=" * 60)
    print("多类别缺陷检测演示")
    print("=" * 60)
    
    from src.multitask import DefectType, DEFECT_TYPES
    
    print("\n支持的缺陷类型:")
    for defect_type in [d for d in DefectType if d != DefectType.NORMAL]:
        info = DEFECT_TYPES[defect_type]
        print(f"  {defect_type.value}. {info['name']} ({info['name_en']}) - "
              f"严重度: {info['severity']} - {info['description']}")
    
    print("\n1. 初始化缺陷检测器（多类别模式）...")
    detector = DefectDetector(config_path)
    
    print("\n2. 生成包含多种缺陷类型的测试图像...")
    camera = DummyCameraArray(num_cameras=1, width=640, height=480)
    camera.start_all()
    
    frames = camera.get_all_frames()
    ref_image = list(frames.values())[0]
    
    test_image = ref_image.copy()
    
    scratch_mask = np.zeros_like(test_image[:, :, 0], dtype=bool)
    cv2.line(scratch_mask, (100, 100), (200, 300), True, 3)
    test_image[scratch_mask] = test_image[scratch_mask] // 2
    
    dent_mask = np.zeros_like(test_image[:, :, 0], dtype=bool)
    cv2.circle(dent_mask, (350, 200), 25, True, -1)
    test_image[dent_mask] = test_image[dent_mask] // 3
    
    crack_mask = np.zeros_like(test_image[:, :, 0], dtype=bool)
    pts = np.array([[450, 100], [470, 150], [460, 180], [480, 220], [475, 250]], np.int32)
    cv2.polylines(crack_mask, [pts], False, True, 2)
    test_image[crack_mask] = test_image[crack_mask] // 2
    
    burr_mask = np.zeros_like(test_image[:, :, 0], dtype=bool)
    cv2.drawContours(burr_mask, [np.array([[500, 350], [530, 340], [540, 380], [520, 390], [510, 370]])], 0, True, -1)
    test_image[burr_mask] = test_image[burr_mask] // 2
    
    detector.set_reference_model(ref_image)
    
    print("\n3. 执行多类别缺陷检测...")
    results = detector.detect_defects(test_image)
    
    print(f"\n   检测到 {results['num_defects']} 个缺陷")
    
    print("\n4. 缺陷分类结果:")
    for defect in results['defect_regions']:
        defect_type = defect.get('type', DefectType.UNKNOWN)
        type_info = DEFECT_TYPES.get(defect_type, {})
        print(f"   缺陷 #{defect['id']}:")
        print(f"     类型: {type_info.get('name', '未知')}")
        print(f"     面积: {defect['area']:.1f} 像素")
        print(f"     位置: ({defect['centroid'][0]:.0f}, {defect['centroid'][1]:.0f})")
    
    print("\n5. 统计信息:")
    stats = detector.get_statistics(results)
    print(f"   总缺陷数: {stats['num_defects']}")
    print(f"   按类型统计: {stats.get('defect_type_counts', {})}")
    print(f"   综合评分: {stats['overall_score']:.3f}")
    
    output_dir = 'output/multi_class_demo'
    os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(os.path.join(output_dir, 'reference.png'), cv2.cvtColor(ref_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, 'test_multi_defects.png'), cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
    
    detector.save_defect_image(test_image, results, 'detection_result.png')
    print(f"\n结果已保存到: {output_dir}")
    
    camera.stop_all()
    print("\n多类别检测演示完成!")


def multitask_train_mode(config_path: str):
    print("=" * 60)
    print("多任务学习训练模式")
    print("=" * 60)
    
    from src.multitask import MultiTaskNeRF, MultiTaskTrainer, DefectType
    
    print("\n1. 初始化多任务 NeRF 模型...")
    model = MultiTaskNeRF(
        hidden_dim=256,
        num_layers=8,
        num_defect_types=len(DefectType)
    )
    
    print(f"   模型参数:")
    print(f"     共享编码器参数: {sum(p.numel() for p in model.shared_encoder.parameters()):,}")
    print(f"     RGB 重建头参数: {sum(p.numel() for p in model.rgb_head.parameters()):,}")
    print(f"     密度头参数: {sum(p.numel() for p in model.density_head.parameters()):,}")
    print(f"     缺陷检测头参数: {sum(p.numel() for p in model.defect_head.parameters()):,}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"     总参数: {total_params:,}")
    
    print("\n2. 初始化多任务训练器...")
    trainer = MultiTaskTrainer(model)
    
    print("\n3. 模拟训练数据...")
    batch_size = 1024
    num_epochs = 5
    
    print(f"\n4. 开始多任务训练 ({num_epochs} epochs)...")
    for epoch in range(num_epochs):
        xyz = torch.randn(batch_size, 3).cuda() if torch.cuda.is_available() else torch.randn(batch_size, 3)
        viewdirs = torch.randn(batch_size, 3).cuda() if torch.cuda.is_available() else torch.randn(batch_size, 3)
        
        targets = {
            'rgb_target': torch.rand(batch_size, 3).to(xyz.device),
            'sigma_target': torch.rand(batch_size, 1).to(xyz.device),
            'defect_target': {
                'class_labels': torch.randint(0, len(DefectType), (batch_size,)).to(xyz.device),
                'severity': torch.rand(batch_size).to(xyz.device),
                'bbox': torch.rand(batch_size, 4).to(xyz.device)
            }
        }
        
        loss_dict = trainer.train_step(xyz, viewdirs, targets, freeze_encoder=(epoch < 2))
        
        print(f"   Epoch {epoch+1}/{num_epochs}: "
              f"RGB Loss: {loss_dict.get('rgb', 0):.4f}, "
              f"Sigma Loss: {loss_dict.get('sigma', 0):.4f}, "
              f"Defect Cls Loss: {loss_dict.get('defect_cls', 0):.4f}, "
              f"Total: {loss_dict.get('total', 0):.4f}")
    
    checkpoint_path = 'checkpoints/multitask/multitask_nerf.pth'
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'defect_types': [d.name for d in DefectType]
    }, checkpoint_path)
    print(f"\n模型已保存到: {checkpoint_path}")
    print("\n多任务训练演示完成!")


def self_supervised_pretrain_mode(config_path: str):
    print("=" * 60)
    print("自监督学习预训练模式")
    print("=" * 60)
    
    print("\n自监督学习方法:")
    print("  1. 对比学习 (SimCLR, MoCo)")
    print("  2. 掩码图像建模 (MAE)")
    print("  3. 自训练 (Mean Teacher, 伪标签)")
    
    print("\n1. 初始化掩码图像建模 (MAE)...")
    from src.self_supervised import MaskedImageModeling
    
    mae = MaskedImageModeling(
        img_size=224,
        patch_size=16,
        mask_ratio=0.75
    )
    
    total_params = sum(p.numel() for p in mae.parameters())
    print(f"   MAE 模型参数: {total_params:,}")
    
    print("\n2. 初始化对比学习 (SimCLR)...")
    from src.self_supervised import ContrastiveLearning, AugmentationPipeline
    
    encoder_backbone = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 256)
    )
    
    cl_model = ContrastiveLearning(
        encoder=encoder_backbone,
        method='simclr',
        feature_dim=256
    )
    print(f"   对比学习模型参数: {sum(p.numel() for p in cl_model.parameters()):,}")
    
    print("\n3. 初始化自训练框架...")
    from src.self_supervised import SelfTraining
    
    base_model = nn.Sequential(
        nn.Linear(256, 9)
    )
    
    self_trainer = SelfTraining(
        student_model=base_model,
        device='cpu',
        confidence_threshold=0.7
    )
    
    print("\n4. 模拟自监督预训练...")
    num_steps = 10
    
    print(f"\n   开始 MAE 预训练 ({num_steps} 步)...")
    optimizer = torch.optim.Adam(mae.parameters(), lr=1e-4)
    
    for step in range(num_steps):
        dummy_images = torch.randn(4, 3, 224, 224)
        output = mae(dummy_images)
        loss = output['loss']
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 5 == 0:
            print(f"     Step {step+1}: MAE Loss = {loss.item():.4f}")
    
    print(f"\n   开始对比学习预训练 ({num_steps} 步)...")
    aug_pipeline = AugmentationPipeline(strength=0.5)
    optimizer_cl = torch.optim.Adam(cl_model.parameters(), lr=1e-4)
    
    for step in range(num_steps):
        dummy_image = torch.rand(3, 224, 224)
        x1, x2 = aug_pipeline(dummy_image)
        x1, x2 = x1.unsqueeze(0), x2.unsqueeze(0)
        
        loss, _ = cl_model.model(x1, x2)
        
        optimizer_cl.zero_grad()
        loss.backward()
        optimizer_cl.step()
        
        if (step + 1) % 5 == 0:
            print(f"     Step {step+1}: SimCLR Loss = {loss.item():.4f}")
    
    print("\n5. 自监督学习优势:")
    print("   • 利用未标注数据，减少人工标注依赖")
    print("   • 预训练模型泛化能力更强")
    print("   • 持续学习能力: 线上收集的数据自动优化")
    print("   • 小样本学习: 少量标注即可达到高精度")
    
    checkpoint_dir = 'checkpoints/self_supervised'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    torch.save(mae.state_dict(), os.path.join(checkpoint_dir, 'mae_pretrained.pth'))
    torch.save(cl_model.state_dict(), os.path.join(checkpoint_dir, 'simclr_pretrained.pth'))
    
    print(f"\n预训练模型已保存到: {checkpoint_dir}")
    print("\n自监督预训练演示完成!")


def main():
    args = parse_args()
    
    os.makedirs('output', exist_ok=True)
    os.makedirs('checkpoints/nerf', exist_ok=True)
    os.makedirs('checkpoints/multitask', exist_ok=True)
    os.makedirs('checkpoints/self_supervised', exist_ok=True)
    os.makedirs('engines', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    if args.mode == 'train':
        train_mode(args.config, args.data)
    elif args.mode == 'infer':
        inference_mode(args.config, args.checkpoint)
    elif args.mode == 'ui':
        ui_mode(args.config)
    elif args.mode == 'demo':
        demo_mode(args.config)
    elif args.mode == 'benchmark':
        benchmark_mode(args.config)
    elif args.mode == 'fast_demo':
        fast_demo_mode(args.config)
    elif args.mode == 'multitask_train':
        multitask_train_mode(args.config)
    elif args.mode == 'self_supervised_pretrain':
        self_supervised_pretrain_mode(args.config)
    elif args.mode == 'multi_class_demo':
        multi_class_demo_mode(args.config)


if __name__ == '__main__':
    main()
