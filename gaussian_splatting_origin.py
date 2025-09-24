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

def initialize_gaussians(num_points=1000):
    """잎 텐서로 Gaussian 초기화."""
    N = num_points
    # 직접 초기화로 비잎 텐서 방지
    positions = torch.empty(N, 3, device=device, requires_grad=True)
    torch.nn.init.uniform_(positions, -1, 1)  # [-1,1] 범위로 초기화
    colors = torch.empty(N, 3, device=device, requires_grad=True)
    torch.nn.init.uniform_(colors, 0, 1)  # [0,1] RGB
    scales = torch.full((N, 3), 0.01, device=device, requires_grad=True)
    rotations = torch.tensor([[1, 0, 0, 0]] * N, dtype=torch.float32, device=device, requires_grad=True)
    opacities = torch.full((N,), 0.5, device=device, requires_grad=True)
    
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
    S = torch.diag_embed(scale)
    return R @ S @ S @ R.transpose(-1, -2)

def project_to_2d(positions: torch.Tensor, cov3d: torch.Tensor, extrinsic: torch.Tensor, intrinsic: torch.Tensor) -> tuple:
    hom_pos = torch.cat([positions, torch.ones_like(positions[:, :1])], dim=1)
    cam_pos = (extrinsic @ hom_pos.T).T[:, :3]
    
    z = cam_pos[:, 2:3]
    J = torch.zeros(positions.shape[0], 3, 3, device=device)
    J[:, 0, 0] = intrinsic[0, 0] / z.squeeze()
    J[:, 1, 1] = intrinsic[1, 1] / z.squeeze()
    J[:, 0, 2] = -cam_pos[:, 0] * intrinsic[0, 0] / (z.squeeze() ** 2)
    J[:, 1, 2] = -cam_pos[:, 1] * intrinsic[1, 1] / (z.squeeze() ** 2)
    
    W = extrinsic[:3, :3]
    cov2d = J @ W @ cov3d @ W.T @ J.transpose(-1, -2)
    means2d = cam_pos[:, :2] / z
    return means2d, cov2d[:, :2, :2]

# --- 렌더링 ---
def render_image(means2d: torch.Tensor, cov2d: torch.Tensor, colors: torch.Tensor, opacities: torch.Tensor, depths: torch.Tensor, height: int, width: int) -> torch.Tensor:
    sort_idx = torch.argsort(depths, descending=True)
    means2d, cov2d, colors, opacities = [t[sort_idx] for t in [means2d, cov2d, colors, opacities]]
    
    # 공분산 행렬 안정화
    cov2d = cov2d + torch.eye(2, device=cov2d.device) * 1e-6  # 대각선에 작은 값 추가
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1]**2
    det = torch.clamp(det, min=1e-6, max=1e6)  # NaN/Inf 방지
    inv_cov = torch.zeros_like(cov2d)
    inv_cov[:, 0, 0] = cov2d[:, 1, 1] / det
    inv_cov[:, 1, 1] = cov2d[:, 0, 0] / det
    inv_cov[:, 0, 1] = inv_cov[:, 1, 0] = -cov2d[:, 0, 1] / det
    
    y, x = torch.meshgrid(torch.arange(height, device=means2d.device), torch.arange(width, device=means2d.device), indexing='ij')
    pixels = torch.stack([x.flatten() + 0.5, y.flatten() + 0.5], dim=1)
    image = torch.zeros(height, width, 3, device=means2d.device)
    image_flat = image.view(-1, 3)
    accum_alpha = torch.ones(height * width, device=means2d.device)
    
    for i in range(means2d.shape[0]):
        delta = pixels - means2d[i].unsqueeze(0)
        exponent = -0.5 * torch.sum(delta * (delta @ inv_cov[i]), dim=1)
        exponent = torch.clamp(exponent, min=-10, max=0)  # 오버플로우 방지
        weight = torch.exp(exponent)
        alpha = weight * opacities[i]
        image_flat += alpha.unsqueeze(1) * colors[i] * accum_alpha.unsqueeze(1)
        accum_alpha = accum_alpha * (1 - alpha)
    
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
        {'params': gaussians['scales'], 'lr': 1e-4},
        {'params': gaussians['rotations'], 'lr': 1e-4},
        {'params': gaussians['opacities'], 'lr': 1e-2}
    ])

    for epoch in range(7000):  # 7000 에포크로 설정
        total_loss = 0
        for img_idx in range(36):
            cov3d = get_covariance_3d(gaussians['scales'], gaussians['rotations'])
            means2d, cov2d = project_to_2d(gaussians['positions'], cov3d, extrinsics[img_idx], intrinsics[img_idx])
            depths = (extrinsics[img_idx] @ torch.cat([gaussians['positions'], torch.ones_like(gaussians['positions'][:, :1])], dim=1).T).T[:, 2]
            
            # depths 안정성 점검
            if torch.isnan(depths).any() or torch.isinf(depths).any():
                print(f"NaN/Inf in depths at Image {img_idx}")
                return
            
            rendered = render_image(means2d, cov2d, gaussians['colors'], torch.sigmoid(gaussians['opacities']), depths, height, width)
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
            gaussians['scales'] = torch.clamp(gaussians['scales'], min=1e-4, max=0.1).detach().requires_grad_(True)
            
            # Compute gradients
            pos_grad = torch.norm(gaussians['positions'].grad, dim=1) if gaussians['positions'].grad is not None else torch.zeros_like(gaussians['opacities'])
            scale_grad = torch.norm(gaussians['scales'].grad, dim=1) if gaussians['scales'].grad is not None else torch.zeros_like(gaussians['opacities'])
            
            # Densify: Split large-gradient or oversized Gaussians
            to_split = (pos_grad > 0.005) | (torch.max(gaussians['scales'], dim=1).values > 0.05)
            if to_split.any() and gaussians['positions'].shape[0] > 0:
                new_pos = (gaussians['positions'][to_split] + torch.randn_like(gaussians['positions'][to_split]) * 0.01).detach().requires_grad_(True)
                new_colors = gaussians['colors'][to_split].detach().requires_grad_(True)
                new_scales = (gaussians['scales'][to_split] * 0.5).detach().requires_grad_(True)
                new_rot = gaussians['rotations'][to_split].detach().requires_grad_(True)
                new_opac = gaussians['opacities'][to_split].detach().requires_grad_(True)
                
                for key in gaussians:
                    gaussians[key] = torch.cat([gaussians[key], locals()[f'new_{key[0:-1]}' if key != 'opacities' else 'new_opac']], dim=0)
            
            # Prune: Only after 1000 epochs to avoid early over-pruning
            if epoch >= 1000:
                keep = torch.sigmoid(gaussians['opacities']) > 0.001
                if keep.sum() > 0:
                    for key in gaussians:
                        gaussians[key] = gaussians[key][keep].detach().requires_grad_(True)
            
            # Re-attach optimizer
            optimizer = torch.optim.Adam([
                {'params': gaussians['positions'], 'lr': 1e-3},
                {'params': gaussians['colors'], 'lr': 1e-2},
                {'params': gaussians['scales'], 'lr': 1e-4},
                {'params': gaussians['rotations'], 'lr': 1e-4},
                {'params': gaussians['opacities'], 'lr': 1e-2}
            ])
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss / 36}, Gaussians: {gaussians['positions'].shape[0]}")
            if gaussians['positions'].shape[0] == 0:
                print("All Gaussians pruned, stopping...")
                return
    
    # PLY 저장
    import plyfile
    import numpy as np
    
    if gaussians['positions'].shape[0] == 0:
        print("No Gaussians to save, skipping PLY export.")
        return
    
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
    
    el = plyfile.PlyElement.describe(vertices, 'vertex')
    plyfile.PlyData([el]).write('output.ply')

if __name__ == "__main__":
    main()