import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from sklearn.datasets import make_blobs
import matplotlib as mpl

# --- K-meansのコアロジック (再掲) ---
def assign_clusters(X, centroids):
    distances = np.sqrt(((X[:, np.newaxis] - centroids) ** 2).sum(axis=2))
    return np.argmin(distances, axis=1)

def update_centroids(X, labels, K):
    new_centroids = np.array([X[labels == k].mean(axis=0) if np.sum(labels == k) > 0 else centroids[k] for k in range(K)])
    return new_centroids

# --- アニメーション設定 ---
K = 3 # クラスタ数
NUM_ITER = 1000 # 最大イテレーション回数 (収束しない場合の上限)
FPS = 5 # 1秒あたりのフレーム数（動画の滑らかさ）
FRAME_PER_STEP = 10 # セントロイドの移動にかけるフレーム数

# 1. サンプルデータの生成
X, y_true = make_blobs(n_samples=300, centers=K, cluster_std=0.80, random_state=42)

# 2. 初期化と履歴の記録
centroids = X[np.random.choice(X.shape[0], K, replace=False)]
labels = np.zeros(X.shape[0], dtype=int)
full_animation_frames = [] # 全てのアニメーションフレームを格納

# カラーマップの設定 (K個のクラスタに色を割り当てる)
cmap = plt.get_cmap('viridis', K) # 'viridis'は比較的見やすいカラーマップ

print("Starting K-means iterations and recording animation frames...")

for i in range(1, NUM_ITER + 1): # イテレーション回数を1から開始
    prev_centroids = centroids.copy()

    # --- ステップ1: 割り当て前の状態 (データ点の色は前回と同じ、セントロイドは現在の位置) ---
    full_animation_frames.append({
        'centroids': prev_centroids.copy(), 
        'labels': labels.copy(), 
        'step': 'Before Assignment', 
        'iter': i
    })
    
    # --- ステップ2: データ点の割り当て (色が変わる) ---
    new_labels = assign_clusters(X, centroids)
    
    full_animation_frames.append({
        'centroids': prev_centroids.copy(), 
        'labels': new_labels.copy(), 
        'step': 'Assignment Completed', 
        'iter': i
    })
    
    # --- ステップ3: セントロイドの更新位置を計算 ---
    next_centroids = update_centroids(X, new_labels, K)

    # 収束判定
    if np.allclose(centroids, next_centroids):
        print(f"Converged at iteration {i}. Stopping.")
        # 収束後の最終状態を記録して終了
        full_animation_frames.append({
            'centroids': next_centroids.copy(), 
            'labels': new_labels.copy(), 
            'step': 'Converged', 
            'iter': i
        })
        break
    
    # --- ステップ4: セントロイドの移動アニメーション ---
    # prev_centroidsからnext_centroidsまで滑らかに移動
    for f in range(1, FRAME_PER_STEP + 1):
        # 線形補間
        interp_centroids = prev_centroids + (next_centroids - prev_centroids) * (f / FRAME_PER_STEP)
        full_animation_frames.append({
            'centroids': interp_centroids.copy(), 
            'labels': new_labels.copy(), 
            'step': 'Centroid Moving', 
            'iter': i
        })

    # セントロイドを新しい位置に更新
    centroids = next_centroids
    labels = new_labels # ラベルも更新しておく (次のイテレーションのため)

print(f"Total animation frames generated: {len(full_animation_frames)}")


# --- アニメーションの描画設定 ---
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_title('K-means Algorithm Visualization')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')

# 軸の範囲を固定
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)

# データ点とセントロイドの初期描画
# データ点は初期状態では灰色
scatter = ax.scatter(X[:, 0], X[:, 1], c='gray', s=50, alpha=0.8, cmap=cmap, vmin=0, vmax=K-1)
# セントロイドはクラスタの色とは異なる明るい色で、大きなXマーカー
centroid_dots = ax.scatter(
    centroids[:, 0], centroids[:, 1], 
    c=np.arange(K), # クラスタIDで色分け
    marker='X', s=250, edgecolor='black', linewidth=1.5,
    label='Centroids', cmap=cmap, vmin=0, vmax=K-1
)

ax.legend() # 凡例を表示

def update(frame_data):
    """アニメーションの各フレームを更新する関数"""
    current_centroids = frame_data['centroids']
    current_labels = frame_data['labels']
    step = frame_data['step']
    current_iter = frame_data['iter']
    
    ax.set_title(f'K-means Iteration: {current_iter} - {step}')

    # データ点の色を更新 (割り当て完了時、またはセントロイド移動中)
    if step == 'Assignment Completed' or step == 'Centroid Moving' or step == 'Converged':
        scatter.set_array(current_labels) # ラベルに基づいて色を更新
        
    # セントロイドの位置を更新
    centroid_dots.set_offsets(current_centroids) 
    
    # セントロイドの色は、クラスタIDに基づいて変更しない（常に同じ色にするか、cmapで割り当てるか）
    # 今回は cmap を使っているので、クラスタIDで色分け
    centroid_dots.set_array(np.arange(K)) 
    
    return scatter, centroid_dots

# アニメーションの作成
ani = animation.FuncAnimation(
    fig, 
    update, 
    frames=full_animation_frames, 
    interval=1000/FPS, # 1000ms / FPS = 各フレームの表示時間
    blit=True
)

# ----------------------------------------------------
# *** MP4として保存する処理 ***
# ----------------------------------------------------

# FFmpegのパスを明示的に指定する場合 (必要であればコメント解除してパスを修正)
# mpl.rcParams['animation.ffmpeg_path'] = r'C:\FFmpeg\bin\ffmpeg.exe'

print(f"Saving animation to 'kmeans_visualization_imageio.mp4' with {FPS} fps...")
try:
    # 修正点: extra_argsを削除する
    ani.save('kmeans_visualization.mp4', writer='ffmpeg', fps=FPS) 
    print("Saving complete using FFmpeg.")

except Exception as e:
    # もしここでまたエラーが出る場合は、次のステップに進みます
    print("\n--- ERROR ---")
    print("動画の保存に失敗しました。")
    print(f"エラー詳細: {e}")

# jupyter/vscode 環境などでは plt.show() で表示可能
plt.show() # アニメーションの表示 (保存が完了した後)