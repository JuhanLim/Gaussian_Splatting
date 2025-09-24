import torch
import numpy as np
from PIL import Image, ExifTags
import math
import os

# 장치 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# --- 데이터 로드 및 초기화 ---
def load_images_and_exif(image_folder, num_images=36, resize=(256, 256)):
    """이미지와 EXIF에서 내부 파라미터 로드, 리사이즈 추가."""
    images = []
    intrinsics = []
    for i in range(1, num_images + 1):
        img_path = f"{image_folder}/{i:03d}.JPG"
        img = Image.open(img_path).resize(resize, Image.LANCZOS)
        images.append(torch.from_numpy(np.array(img)).float() / 255.0)
        
        exif_data = img.getexif()
        if exif_data:
            exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items()}
            focal_length_raw = exif.get('FocalLength', None)
            focal_length = float(focal_length_raw) if focal_length_raw else 1000.0
            sensor_width = 36.0
            fx = fy = (focal_length / sensor_width) * img.width
            cx, cy = img.width / 2, img.height / 2
        else:
            fx = fy = 1000.0
            cx, cy = img.width / 2, img.height / 2
        
        intrinsic = torch.tensor([
            [fx, 0, cx, 0],
            [0, fy, cy, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=torch.float32, device=device)
        intrinsics.append(intrinsic)
    
    return torch.stack(images).to(device), intrinsics

def initialize_camera_poses(num_images=36, radius=2.0):
    extrinsics = []
    for i in range(num_images):
        theta = 2 * np.pi * i / num_images
        R = torch.tensor([
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)]
        ], dtype=torch.float32, device=device)
        t = torch.tensor([radius * np.sin(theta), 0, radius * np.cos(theta)], dtype=torch.float32, device=device)
        Rt = torch.eye(4, device=device)
        Rt[:3, :3] = R
        Rt[:3, 3] = t
        extrinsics.append(Rt)
    return extrinsics

def initialize_gaussians(num_points=10000):  # 드론 데이터에 대해 가우시안 수 증가
    """드론 영상에 대한 가우시안 초기화 - 넓은 영역과 다양한 깊이 고려"""
    N = num_points
    
    # 드론 영상에 대한 최적화된 초기화
    # 더 넓은 공간에 고르게 분포 - requires_grad=True 설정
    positions = torch.zeros(N, 3, device=device, requires_grad=True)
    
    # 넓은 공간에 고르게 분포시키기 위한 전략
    grid_size = int(N ** (1/3))  # 대략적인 3D 그리드 크기
    grid_points = torch.linspace(-0.5, 0.5, grid_size, device=device)
    x, y, z = torch.meshgrid(grid_points, grid_points, grid_points, indexing='ij')
    grid_positions = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)
    
    # 그리드 포인트에 노이즈 추가
    if grid_positions.shape[0] >= N:
        indices = torch.randperm(grid_positions.shape[0], device=device)[:N]
        positions_data = grid_positions[indices] + torch.randn(N, 3, device=device) * 0.5 / grid_size
        positions = torch.nn.Parameter(positions_data, requires_grad=True)
    else:
        # 그리드 포인트가 부족한 경우 랜덤 추가
        positions_data = torch.zeros(N, 3, device=device)
        positions_data[:grid_positions.shape[0]] = grid_positions
        positions_data[grid_positions.shape[0]:] = torch.randn(N - grid_positions.shape[0], 3, device=device) * 0.3
        positions = torch.nn.Parameter(positions_data, requires_grad=True)
    
    # 드론 영상에 대한 최적화된 초기값 - 모두 requires_grad=True 설정
    colors = torch.nn.Parameter(torch.ones(N, 3, device=device) * 0.5, requires_grad=True)
    scales = torch.nn.Parameter(torch.ones(N, 3, device=device) * 0.003, requires_grad=True)  # 더 작은 초기 스케일
    rotations_data = torch.zeros(N, 4, device=device)
    rotations_data[:, 0] = 1.0  # w, x, y, z
    rotations = torch.nn.Parameter(rotations_data, requires_grad=True)
    opacities = torch.nn.Parameter(torch.zeros(N, device=device) - 3.0, requires_grad=True)  # 더 낮은 초기 불투명도
    
    gaussians = {
        'positions': positions,
        'colors': colors,
        'scales': scales,
        'rotations': rotations,
        'opacities': opacities
    }
    
    # 디버깅: 잎 텐서 확인
    for key, tensor in gaussians.items():
        print(f"{key} is_leaf: {tensor.is_leaf}, requires_grad: {tensor.requires_grad}")
    
    return gaussians

# --- Gaussian 표현 및 투영 ---
def quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """벡터화된 쿼터니언 -> 회전 행렬 변환."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w], dim=-1),
        torch.stack([2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w], dim=-1),
        torch.stack([2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2], dim=-1)
    ], dim=-2)

def get_covariance_3d(scale: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    R = quaternion_to_rotation_matrix(rotation)
    # 절대값 사용 및 엄격한 클램핑으로 안정성 강화
    scale_clamped = torch.abs(scale).clamp(min=1e-4, max=0.5)
    S = torch.diag_embed(scale_clamped)
    return R @ S @ S @ R.transpose(-1, -2)

def project_to_2d(positions: torch.Tensor, cov3d: torch.Tensor, extrinsic: torch.Tensor, intrinsic: torch.Tensor) -> tuple:
    """
    드론 카메라에 대한 특별한 처리를 추가한 투영 함수
    """
    hom_pos = torch.cat([positions, torch.ones_like(positions[:, :1])], dim=1)
    cam_pos = (extrinsic @ hom_pos.T).T[:, :3]
    
    # 드론 데이터에 대한 더 엄격한 z값 클램핑 (넓은 깊이 범위 고려)
    z = torch.clamp(cam_pos[:, 2:3], min=1e-5, max=1e5)
    eps = 1e-10  # 안정성을 위한 작은 값
    
    # 자코비안 계산 안정화
    J = torch.zeros(positions.shape[0], 3, 3, device=device)
    z_squeezed = z.squeeze()
    J[:, 0, 0] = intrinsic[0, 0] / z_squeezed
    J[:, 1, 1] = intrinsic[1, 1] / z_squeezed
    J[:, 0, 2] = -cam_pos[:, 0] * intrinsic[0, 0] / (z_squeezed ** 2 + eps)
    J[:, 1, 2] = -cam_pos[:, 1] * intrinsic[1, 1] / (z_squeezed ** 2 + eps)
    
    # 드론 카메라의 조감도 각도 처리를 위한 추가 안정화
    W = extrinsic[:3, :3]
    cov2d = J @ W @ cov3d @ W.T @ J.transpose(-1, -2)
    
    # 전체 공분산 행렬에서 2x2 부분만 추출
    cov2d_2x2 = cov2d[:, :2, :2]
    
    # 드론 카메라의 넓은 시야에 대한 추가 안정화 (2x2 행렬에 적용)
    stabilized_cov2d = cov2d_2x2 + torch.eye(2, device=device)[None, :, :] * 1e-6
    
    means2d = cam_pos[:, :2] / z
    return means2d, stabilized_cov2d

# --- 렌더링 ---
def render_image(means2d: torch.Tensor, cov2d: torch.Tensor, colors: torch.Tensor, 
               opacities: torch.Tensor, depths: torch.Tensor, height: int, width: int, 
               batch_size: int = 64, img_idx: int = -1) -> torch.Tensor:
    """
    이미지 인덱스를 추가하여 특정 이미지에 대한 디버깅 가능
    """
    """
    하이브리드 렌더링 (멀티 GPU + 배치 처리)
    """
    # 공분산 행렬 안정화 (더 엄격한 클램핑)
    cov2d = cov2d + torch.eye(2, device=means2d.device) * 1e-4  # 대각선 요소 더 증가
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1]**2
    det = torch.clamp(det, min=1e-6, max=1e3)  # 더 엄격한 범위
    
    # 특정 이미지에서 문제가 발생하는 경우 추가 디버깅
    if 5 <= img_idx <= 31 and torch.isnan(det).any() or torch.isinf(det).any():
        print(f"  - NaN/Inf in determinant for image {img_idx} detected during rendering")
        
    # 에폭이 높아지면 가우시안 수가 많아지므로 더 작은 배치 사이즈 사용
    if means2d.shape[0] > 50000:  # 가우시안 수가 많은 경우
        batch_size = min(batch_size, 32)  # 배치 사이즈 자동 감소
    inv_cov = torch.zeros_like(cov2d)
    inv_cov[:, 0, 0] = cov2d[:, 1, 1] / det
    inv_cov[:, 1, 1] = cov2d[:, 0, 0] / det
    inv_cov[:, 0, 1] = inv_cov[:, 1, 0] = -cov2d[:, 0, 1] / det
    
    # 픽셀 좌표 생성
    y, x = torch.meshgrid(torch.arange(height, device=means2d.device), 
                         torch.arange(width, device=means2d.device), indexing='ij')
    pixels = torch.stack([x.flatten() + 0.5, y.flatten() + 0.5], dim=1)
    
    # 출력 이미지 초기화
    image = torch.zeros(height, width, 3, device=means2d.device)
    image_flat = image.view(-1, 3)
    accum_alpha = torch.ones(height * width, device=means2d.device)
    
    # GPU별 작업 분배
    num_gpus = min(torch.cuda.device_count(), 2)  # 최대 2개 GPU 사용
    if num_gpus > 1:
        # GPU간 메모리 균형을 위한 동적 분할
        chunk_sizes = [means2d.shape[0] // num_gpus + (1 if x < means2d.shape[0] % num_gpus else 0) 
                      for x in range(num_gpus)]
        
        outputs = []
        for gpu_id in range(num_gpus):
            start_idx = sum(chunk_sizes[:gpu_id])
            end_idx = start_idx + chunk_sizes[gpu_id]
            
            with torch.cuda.device(gpu_id):
                # 현재 GPU 작업 영역
                gpu_means = means2d[start_idx:end_idx].to(f'cuda:{gpu_id}')
                gpu_colors = colors[start_idx:end_idx].to(f'cuda:{gpu_id}')
                gpu_opacities = opacities[start_idx:end_idx].to(f'cuda:{gpu_id}')
                gpu_inv_cov = inv_cov[start_idx:end_idx].to(f'cuda:{gpu_id}')
                
                # GPU 내 배치 처리
                gpu_output = torch.zeros(height, width, 3, device=f'cuda:{gpu_id}')
                gpu_output_flat = gpu_output.view(-1, 3)
                gpu_accum_alpha = torch.ones(height * width, device=f'cuda:{gpu_id}')
                
                y, x = torch.meshgrid(torch.arange(height, device=f'cuda:{gpu_id}'), 
                                     torch.arange(width, device=f'cuda:{gpu_id}'), indexing='ij')
                pixels = torch.stack([x.flatten() + 0.5, y.flatten() + 0.5], dim=1)
                
                for b_start in range(0, gpu_means.shape[0], batch_size):
                    b_end = min(b_start + batch_size, gpu_means.shape[0])
                    batch_means = gpu_means[b_start:b_end]  # [batch, 2]
                    batch_inv_cov = gpu_inv_cov[b_start:b_end]  # [batch, 2, 2]
                    batch_colors = gpu_colors[b_start:b_end]  # [batch, 3]
                    batch_opacities = gpu_opacities[b_start:b_end]  # [batch]
                    
                    batch_means = batch_means.to(f'cuda:{gpu_id}')
                    # 메모리 효율성을 위해 작은 단위로 분할 처리
                    pixel_batch_size = 16384  # 픽셀 배치 사이즈 감소
                    num_pixel_batches = (pixels.shape[0] + pixel_batch_size - 1) // pixel_batch_size
                    
                    for pb in range(num_pixel_batches):
                        p_start = pb * pixel_batch_size
                        p_end = min((pb + 1) * pixel_batch_size, pixels.shape[0])
                        pixel_batch = pixels[p_start:p_end]
                        
                        delta = pixel_batch.unsqueeze(0) - batch_means.unsqueeze(1)  # [batch, pixel_batch, 2]
                        exponent = -0.5 * torch.sum(delta @ batch_inv_cov * delta, dim=-1)  # [batch, pixel_batch]
                        exponent = torch.clamp(exponent, min=-10, max=0)
                        weight = torch.exp(exponent)  # [batch, pixel_batch]
                        alpha = weight * batch_opacities.unsqueeze(1)  # [batch, pixel_batch]
                        
                        # 차원 조정: [batch, pixel_batch, 1] * [batch, 1, 3] * [1, pixel_batch, 1]
                        gpu_accum_alpha_batch = gpu_accum_alpha[p_start:p_end].clone()  # clone으로 복사본 생성
                        contribution = alpha.unsqueeze(2) * batch_colors.unsqueeze(1) * gpu_accum_alpha_batch.unsqueeze(0).unsqueeze(2)
                        gpu_output_flat[p_start:p_end] = gpu_output_flat[p_start:p_end] + contribution.sum(dim=0)  # in-place 연산 피하기
                        
                        # 부분 갱신 (in-place 연산 피하기)
                        gpu_accum_alpha[p_start:p_end] = gpu_accum_alpha_batch * (1 - alpha).prod(dim=0)
                        
                        # 메모리 해제
                        del delta, exponent, weight, alpha, contribution, gpu_accum_alpha_batch
                    
                    torch.cuda.empty_cache()
                
                outputs.append(gpu_output_flat.view(height, width, 3).to('cpu'))
                torch.cuda.empty_cache()
        
        return sum(outputs).clamp(0, 1).to(means2d.device)
    
    else:  # 단일 GPU 배치 처리
        for start_idx in range(0, means2d.shape[0], batch_size):
            end_idx = min(start_idx + batch_size, means2d.shape[0])
            
            # 현재 배치 데이터
            batch_means = means2d[start_idx:end_idx]
            batch_inv_cov = inv_cov[start_idx:end_idx]
            batch_colors = colors[start_idx:end_idx]
            batch_opacities = opacities[start_idx:end_idx]
            
            # 배치 렌더링
            delta = pixels - batch_means.unsqueeze(1)
            exponent = -0.5 * torch.sum(delta * (delta @ batch_inv_cov), dim=2)
            exponent = torch.clamp(exponent, min=-10, max=0)
            weight = torch.exp(exponent)
            alpha = weight * batch_opacities.unsqueeze(1)
            image_flat += alpha * batch_colors.unsqueeze(1) * accum_alpha.unsqueeze(0)
            accum_alpha = accum_alpha * (1 - alpha.squeeze(-1))
        
        # 중간 메모리 정리
        if start_idx % (10 * batch_size) == 0:
            torch.cuda.empty_cache()
    
    output = image_flat.view(height, width, 3).clamp(0, 1)
    if torch.isnan(output).any() or torch.isinf(output).any():
        print("NaN/Inf in rendered image")
    return output

# --- 메인 실행 ---
def main():
    image_folder = "/root/GaussianSplatting/images"
    gt_images, intrinsics = load_images_and_exif(image_folder, resize=(256, 256))
    height, width = gt_images[0].shape[:2]
    extrinsics = initialize_camera_poses()
    gaussians = initialize_gaussians(num_points=1000)

    # 입력 데이터 점검
    if torch.isnan(gt_images).any() or torch.isinf(gt_images).any():
        print("NaN/Inf in gt_images, check input images")
        return
    for i, intrinsic in enumerate(intrinsics):
        if torch.isnan(intrinsic).any() or torch.isinf(intrinsic).any():
            print(f"NaN/Inf in intrinsics[{i}]")
            return
    for i, extrinsic in enumerate(extrinsics):
        if torch.isnan(extrinsic).any() or torch.isinf(extrinsic).any():
            print(f"NaN/Inf in extrinsics[{i}]")
            return

    optimizer = torch.optim.Adam([
        {'params': gaussians['positions'], 'lr': 1e-3},
        {'params': gaussians['colors'], 'lr': 1e-2},
        {'params': gaussians['scales'], 'lr': 5e-5},  # 학습률 감소
        {'params': gaussians['rotations'], 'lr': 5e-5},  # 학습률 감소
        {'params': gaussians['opacities'], 'lr': 1e-2}
    ])

    torch.backends.cudnn.benchmark = True
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"

    for epoch in range(4000):  # 7000 에포크로 설정
        total_loss = 0
        for img_idx in range(36):
            cov3d = get_covariance_3d(gaussians['scales'], gaussians['rotations'])
            means2d, cov2d = project_to_2d(gaussians['positions'], cov3d, extrinsics[img_idx], intrinsics[img_idx])
            depths = (extrinsics[img_idx] @ torch.cat([gaussians['positions'], torch.ones_like(gaussians['positions'][:, :1])], dim=1).T).T[:, 2]
            
            # depths 안정성 점검
            if torch.isnan(depths).any() or torch.isinf(depths).any():
                print(f"NaN/Inf in depths at Image {img_idx}")
                return
            
            # 이미지 인덱스 전달하여 디버깅 가능하게 함
            rendered = render_image(means2d, cov2d, gaussians['colors'], torch.sigmoid(gaussians['opacities']), depths, height, width, img_idx=img_idx)
            
            # Check for NaN/Inf in rendered image immediately
            if torch.isnan(rendered).any() or torch.isinf(rendered).any():
                print(f"NaN/Inf in rendered image at image {img_idx}, skipping update")
                
                # 문제가 발생한 이미지에 대해 추가 디버깅 정보 출력
                with torch.no_grad():
                    nan_count = torch.isnan(rendered).sum().item()
                    inf_count = torch.isinf(rendered).sum().item()
                    print(f"  - NaN count: {nan_count}, Inf count: {inf_count}")
                    
                    # 가우시안 통계 확인
                    nan_pos = torch.isnan(gaussians['positions']).sum().item()
                    nan_scale = torch.isnan(gaussians['scales']).sum().item()
                    if nan_pos > 0 or nan_scale > 0:
                        print(f"  - NaN in gaussians: positions={nan_pos}, scales={nan_scale}")
                    
                    # 문제가 발생한 이미지의 카메라 파라미터 확인
                    print(f"  - Camera extrinsic determinant: {torch.det(extrinsics[img_idx][:3, :3]).item():.6f}")
                    print(f"  - Camera position: {-extrinsics[img_idx][:3, :3].T @ extrinsics[img_idx][:3, 3]}")
                    
                    # 드론 영상의 특정 각도에 대한 특별 처리
                    if 5 <= img_idx <= 31:
                        # 조감도 각도 확인 (드론 영상의 특성)
                        camera_up = extrinsics[img_idx][:3, 1]  # y축이 일반적으로 위를 가리킴
                        # 위를 가리키는 백터와 수직 백터(0,0,1)의 내적
                        up_dot_vertical = torch.dot(camera_up, torch.tensor([0.0, 0.0, 1.0], device=device))
                        print(f"  - Camera angle: up vector dot with vertical = {up_dot_vertical.item():.4f}")
                        
                        if epoch < 20:  # 초기 학습 단계 확장
                            # 초기 에폭에서는 문제 이미지 건너뛰기
                            print(f"  - Skipping problematic drone camera angle in early training")
                        else:
                            # 드론 영상에 대한 특별 처리 - 더 작은 배치 사이즈와 추가 안정화
                            try:
                                smaller_batch = 16  # 드론 영상에 대해 더 작은 배치 사이즈
                                # 깊이 가중치 적용
                                depth_weights = 1.0 / (torch.abs(depths) + 1.0)  # 깊이에 따른 가중치
                                depth_weights = depth_weights / depth_weights.sum()
                                
                                # 가우시안 수가 많은 경우 더 작은 배치 사이즈 사용
                                if means2d.shape[0] > 30000:
                                    smaller_batch = 8  # 더 작은 배치 사이즈
                                
                                rendered = render_image(means2d, cov2d, gaussians['colors'], 
                                                      torch.sigmoid(gaussians['opacities']), depths, 
                                                      height, width, batch_size=smaller_batch, img_idx=img_idx)
                                if not (torch.isnan(rendered).any() or torch.isinf(rendered).any()):
                                    print(f"  - Successfully re-rendered drone view with smaller batch size {smaller_batch}")
                                    # 성공했으면 계속 진행
                                else:
                                    print(f"  - Still failed with smaller batch size, skipping drone view")
                                    continue
                            except Exception as e:
                                print(f"  - Error during re-rendering drone view: {e}")
                                continue
                
                if torch.isnan(rendered).any() or torch.isinf(rendered).any():
                    continue  # Skip this image and move to the next
            
            loss = torch.abs(rendered - gt_images[img_idx]).mean()
            total_loss += loss.item()
            
            print(f"Image {img_idx}, Loss requires_grad: {loss.requires_grad}, grad_fn: {loss.grad_fn}, Loss value: {loss.item()}")
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"NaN/Inf detected at Image {img_idx}, stopping...")
                return
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            torch.cuda.empty_cache()
        
        # Enhanced densification/pruning every 100 epochs, early phase only
        if epoch % 100 == 0 and epoch < 7000:
            # Clamp scales to prevent numerical issues
            gaussians['scales'] = torch.clamp(gaussians['scales'].detach(), min=1e-4, max=0.1).requires_grad_(True)
            
            # Compute gradients
            with torch.no_grad():
                pos_grad = torch.norm(gaussians['positions'].grad, dim=1) if gaussians['positions'].grad is not None else torch.zeros_like(gaussians['opacities'])
                scale_grad = torch.norm(gaussians['scales'].grad, dim=1) if gaussians['scales'].grad is not None else torch.zeros_like(gaussians['opacities'])
            
            # Densify: 드론 영상에 대한 가우시안 분할 전략 조정
            # 넓은 영역에 대해 더 적극적인 분할
            to_split = (pos_grad > 0.002) | (torch.max(gaussians['scales'], dim=1).values > 0.02)
            if to_split.any() and gaussians['positions'].shape[0] > 0:
                new_positions = (gaussians['positions'][to_split] + torch.randn_like(gaussians['positions'][to_split]) * 0.01).requires_grad_(True)
                new_colors = gaussians['colors'][to_split].requires_grad_(True)
                new_scales = (gaussians['scales'][to_split] * 0.5).requires_grad_(True)
                new_rotations = gaussians['rotations'][to_split].requires_grad_(True)
                new_opacities = gaussians['opacities'][to_split].requires_grad_(True)
                
                for key in gaussians:
                    gaussians[key] = torch.cat([gaussians[key], locals()[f'new_{key}']], dim=0)
            
            # 드론 영상에 대한 특화된 가우시안 가지치기 전략
            if epoch >= 500:  # 더 일찌 시작
                # 깊이에 따른 가중치 계산 
                with torch.no_grad():
                    # 각 가우시안의 평균 깊이 계산
                    avg_depths = torch.zeros(gaussians['positions'].shape[0], device=device)
                    for i in range(36):  # 모든 카메라 각도에서의 깊이 평균
                        depths_i = (extrinsics[i] @ torch.cat([gaussians['positions'], 
                                                           torch.ones_like(gaussians['positions'][:, :1])], dim=1).T).T[:, 2]
                        avg_depths += torch.abs(depths_i)
                    avg_depths /= 36.0
                    
                    # 깊이에 따른 가중치 및 불투명도 임계값 조정
                    depth_weights = 1.0 / (avg_depths + 1.0)
                    opacity_threshold = 0.0003 + 0.0002 * depth_weights / depth_weights.max()
                    
                    # 불투명도 및 깊이 기반 가지치기
                    keep = torch.sigmoid(gaussians['opacities']) > opacity_threshold
                    
                # 최소 가우시안 수 유지 (2000개 이상 - 드론 영상에 대해 더 많은 가우시안 필요)
                if keep.sum() > 2000:
                    print(f"Pruning at epoch {epoch}: keeping {keep.sum().item()}/{gaussians['positions'].shape[0]} gaussians")
                    for key in gaussians:
                        gaussians[key] = gaussians[key][keep].requires_grad_(True)
                else:
                    print(f"Skipping pruning at epoch {epoch} to maintain minimum gaussians for drone imagery")
            
            # Re-attach optimizer
            optimizer_params = []
            for key in ['positions', 'colors', 'scales', 'rotations', 'opacities']:
                if not gaussians[key].is_leaf:
                    gaussians[key] = gaussians[key].detach().requires_grad_(True)
                # 학습률 조정
                if key == 'positions':
                    lr = 1e-3
                elif key in ['scales', 'rotations']:
                    lr = 5e-5  # 스케일과 회전에 대한 학습률 감소
                else:
                    lr = 1e-2
                optimizer_params.append({'params': gaussians[key], 'lr': lr})
            optimizer = torch.optim.Adam(optimizer_params)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss / 36}, Gaussians: {gaussians['positions'].shape[0]}")
            if gaussians['positions'].shape[0] == 0:
                print("All Gaussians pruned, stopping...")
                return
    
    # PLY 저장 (상세 정보 추가)
    import plyfile
    import numpy as np
    import time
    
    if gaussians['positions'].shape[0] == 0:
        print("No Gaussians to save, skipping PLY export.")
        return
        
    # 최종 가우시안 통계 출력
    print(f"\n===== Final Gaussian Statistics =====")
    print(f"Total Gaussians: {gaussians['positions'].shape[0]}")
    print(f"Position range: {gaussians['positions'].min().item():.4f} to {gaussians['positions'].max().item():.4f}")
    print(f"Scale range: {gaussians['scales'].min().item():.4f} to {gaussians['scales'].max().item():.4f}")
    print(f"Opacity range: {torch.sigmoid(gaussians['opacities']).min().item():.4f} to {torch.sigmoid(gaussians['opacities']).max().item():.4f}")
    
    positions = gaussians['positions'].detach().cpu().numpy()
    colors = gaussians['colors'].detach().cpu().numpy()
    opacities = torch.sigmoid(gaussians['opacities']).detach().cpu().numpy()
    
    print(f"positions shape: {positions.shape}, colors shape: {colors.shape}, opacities shape: {opacities.shape}")
    
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'f4'), ('green', 'f4'), ('blue', 'f4'), ('alpha', 'f4')]
    N = positions.shape[0]
    vertices = np.zeros(N, dtype=dtype)
    vertices['x'] = positions[:, 0]
    vertices['y'] = positions[:, 1]
    vertices['z'] = positions[:, 2]
    vertices['red'] = colors[:, 0]
    vertices['green'] = colors[:, 1]
    vertices['blue'] = colors[:, 2]
    vertices['alpha'] = opacities
    
    # 타임스탬프 추가하여 여러 버전 저장 가능
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f'output_{timestamp}_{N}_points.ply'
    
    el = plyfile.PlyElement.describe(vertices, 'vertex')
    plyfile.PlyData([el]).write(filename)
    print(f"\nPLY file saved as {filename} with {N} points")
    
    # 원본 이름으로도 저장
    plyfile.PlyData([el]).write('output.ply')
    print(f"PLY file also saved as output.ply")

if __name__ == "__main__":
    main()