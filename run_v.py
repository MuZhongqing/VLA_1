import torch
from sam2.build_sam import build_sam2_video_predictor
import numpy as np
import os

def check_dependencies():
    """检查必要的依赖是否安装"""
    try:
        import decord
        print("✓ decord 已安装")
    except ImportError:
        print("✗ 错误: 未安装 decord 库")
        print("请运行: pip install decord")
        return False
    return True

def simple_video_segmentation(video_path):
    """
    简化的视频分割函数 - 修正版本
    """
    # 检查依赖
    if not check_dependencies():
        return
    
    # 检查视频文件是否存在
    if not os.path.exists(video_path):
        print(f"✗ 错误: 视频文件不存在: {video_path}")
        return
    
    checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    
    try:
        predictor = build_sam2_video_predictor(model_cfg, checkpoint)
        print("✓ SAM2视频预测器加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        try:
            # 初始化视频状态
            print("正在初始化视频...")
            state = predictor.init_state(video_path)
            print(f"✓ 视频初始化完成")
            
            # state 是一个字典，我们需要查看它的结构
            print(f"State 类型: {type(state)}")
            print(f"State 键: {state.keys() if isinstance(state, dict) else 'N/A'}")
            
            # 获取视频信息
            if isinstance(state, dict):
                num_frames = state.get('num_frames', 0)
                print(f"总帧数: {num_frames}")
                
                # 获取第一帧（如果有的话）
                if 'frames' in state and len(state['frames']) > 0:
                    first_frame = state['frames'][0]
                    height, width = first_frame.shape[:2]
                    print(f"视频尺寸: {width}x{height}")
                else:
                    # 如果没有frames信息，使用默认尺寸或从视频文件获取
                    import cv2
                    cap = cv2.VideoCapture(video_path)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.release()
                    print(f"视频尺寸: {width}x{height}")
            else:
                print("State 不是字典类型")
                return
            
            # 在第一帧中心添加点提示
            prompt_coords = np.array([[width//2, height//2]])
            prompt_labels = np.array([1])
            
            print("添加分割提示...")
            # 添加提示 - 注意：这里可能需要调整参数
            try:
                frame_idx, object_ids, masks = predictor.add_new_points_or_box(
                    state, 
                    point_coords=prompt_coords,
                    point_labels=prompt_labels
                )
                print(f"✓ 生成 {len(object_ids)} 个分割对象")
            except Exception as e:
                print(f"✗ 添加提示失败: {e}")
                # 尝试其他参数组合
                try:
                    frame_idx, object_ids, masks = predictor.add_new_points_or_box(
                        state, 
                        points=prompt_coords,
                        labels=prompt_labels
                    )
                    print(f"✓ 生成 {len(object_ids)} 个分割对象")
                except Exception as e2:
                    print(f"✗ 所有提示方式都失败: {e2}")
                    return
            
            print(f"开始传播分割...")
            
            # 传播到整个视频
            processed_frames = 0
            try:
                for frame_idx, object_ids, masks in predictor.propagate_in_video(state):
                    processed_frames += 1
                    if processed_frames % 10 == 0:  # 每10帧打印一次进度
                        print(f"已处理 {processed_frames} 帧")
                
                print(f"✓ 视频分割完成! 总共处理 {processed_frames} 帧")
                
            except Exception as e:
                print(f"✗ 传播过程中出错: {e}")
                import traceback
                traceback.print_exc()
            
        except Exception as e:
            print(f"✗ 处理过程中出错: {e}")
            import traceback
            traceback.print_exc()

# 调试版本：查看state结构
def debug_video_segmentation(video_path):
    """
    调试版本，查看state的具体结构
    """
    checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    
    predictor = build_sam2_video_predictor(model_cfg, checkpoint)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path)
        
        print("=== State 结构分析 ===")
        print(f"State 类型: {type(state)}")
        
        if isinstance(state, dict):
            for key, value in state.items():
                print(f"{key}: {type(value)}")
                if hasattr(value, 'shape'):
                    print(f"  shape: {value.shape}")
                elif isinstance(value, (list, tuple)) and len(value) > 0:
                    print(f"  length: {len(value)}")
                    if hasattr(value[0], 'shape'):
                        print(f"  first element shape: {value[0].shape}")
                elif isinstance(value, (int, float, str, bool)):
                    print(f"  value: {value}")
                else:
                    print(f"  value type: {type(value)}")
        else:
            print("State 的属性:")
            for attr in dir(state):
                if not attr.startswith('_'):
                    try:
                        value = getattr(state, attr)
                        print(f"{attr}: {type(value)}")
                    except:
                        print(f"{attr}: <无法获取>")
        
        return state

# 使用
if __name__ == "__main__":
    video_path = "./demo/data/gallery/01_dog.mp4"
    
    # 先运行调试版本查看state结构
    print("=== 调试状态 ===")
    state = debug_video_segmentation(video_path)
    
    print("\n=== 开始分割 ===")
    simple_video_segmentation(video_path)