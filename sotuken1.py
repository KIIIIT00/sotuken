# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 19:14:42 2020
Rewrited on Mon Sep 30 19:06:23 2024
@author: 未完成ぷろぐらむ
"""

import cv2
import numpy as np

def gray(img):
    imgArray = np.asarray(img)
    imgArray = 0.299 * imgArray[:, :, 0] + 0.587 * imgArray[:, :, 1] + 0.114 * imgArray[:, :, 2]
    imgArray = imgArray.astype(np.uint8)
    return imgArray

def binary(img):
    imgArray = gray(img)
    thread = 100
    binary_img = (imgArray > thread) * 255
    binary_img = binary_img.astype(np.uint8)
    return binary_img

def negative(img):
    imgArray = np.asarray(img)
    imgArray = 255 - imgArray
    return imgArray

#平均化フィルタ
def averaging_kernel(ksize=(5,5)):
    kernel = np.ones(ksize)
    return kernel / np.sum(kernel)

#畳み込み演算。プログラムの内容が分からなくても、畳み込み演算のやり方さえ理解していればOKです。
def convolve(img, kernel):
    imgArray = np.asarray(img)
    if imgArray.ndim == 2:
        paddingImg = np.pad(imgArray, ((kernel.shape[0]//2,), (kernel.shape[1]//2,)), mode='constant')
        shape = (paddingImg.shape[0] - kernel.shape[0] + 1, paddingImg.shape[1] - kernel.shape[1] + 1) + kernel.shape
        strided_image = np.lib.stride_tricks.as_strided(paddingImg, shape, paddingImg.strides*2)
        return np.einsum('kl,ijkl->ij', kernel, strided_image).astype(dtype=np.uint8)
    else:
        paddingImg = np.pad(imgArray, ((kernel.shape[0]//2,), (kernel.shape[1]//2,), (0,)), mode='constant')
        shape = (paddingImg.shape[0] - kernel.shape[0] + 1, paddingImg.shape[1] - kernel.shape[1] + 1) + kernel.shape
        for c in range(paddingImg.shape[2]):
            strided_image = np.lib.stride_tricks.as_strided(paddingImg[:,:,c], shape, paddingImg[:,:,c].strides*2)
            imgArray[:,:,c] = np.einsum('kl,ijkl->ij', kernel, strided_image).astype(dtype=np.uint8)
        return imgArray

def rotation(img):
    imgArray = np.asarray(img)
    imgArray = imgArray[::-1]
    return imgArray

def rgb(img):
    imgArray = np.asarray(img)
    for i in range(imgArray.shape[0]*imgArray.shape[1]):
        #x,yの二重forループは、実はこういう書き方もできます。
        x = i // imgArray.shape[0]
        y = i % imgArray.shape[0]
        
        ###ここから課題1-1: 肌色検出の処理を書く(BGRであることに注意！)
        
    return imgArray

def hsv(img):
    imgArray = np.asarray(img)
    for x in range(imgArray.shape[1]):
        for y in range(imgArray.shape[0]):
            #0~1の範囲にする (BGRは0~255の値をとるので、255で割ると0~1の値になります)
            B = imgArray[y, x, 0]/255.0
            G = imgArray[y, x, 1]/255.0
            R = imgArray[y, x, 2]/255.0
            max1 = max(B,G,R)
            min1 = min(B,G,R)
            diff = max1 - min1
            
            ###ここから課題1-2: 肌色検出の処理を書く
            #ここからH(色相)の計算
            
            #ここからS(色相)の計算
            
            #ここからV(明度)の計算
            
            
            #肌色検出処理
            if 0<H<15 and 45<S<95 and 120<V<155:
                imgArray[y, x, 0] = 255
                imgArray[y, x, 1] = 255
                imgArray[y, x, 2] = 255
            else:
                imgArray[y, x, 0] = 0
                imgArray[y, x, 1] = 0
                imgArray[y, x, 2] = 0
    return imgArray

### 2-1の差分検出については、OpenCVのライブラリを使わない条件を守った上で自由に実装してください。

def gaussian_kernel(ksize=5):
    kernel = np.zeros((ksize, ksize))
    for x in range(ksize):
        for y in range(ksize):
            sigma = 1
            ### ここから課題2-2: ガウシアンフィルタのカーネルを作成してください。
            
    return kernel / np.sum(kernel)  #総和が1になるように計算しています。これを正規化といいます。    

### 3のK-means法については、scikit-learnやOpenCVのライブラリを使わない条件を守った上で自由に実装してください．

def kmeans(img, K, max_iter=100):
    h, w, c = img.shape
    
    # k-means法で扱い易いように配列の形を変化
    # pixels shape: [N(HxW), C]
    pixels = img.reshape(-1, c).astype(np.float32)
    
    # 1. 初期クラスタ中心の決定（ランダムで初期化）
    # 各データ点のインデックスからK個をランダムに選び、初期中心とする
    # centroids shape: [K, C]
    centroids = pixels[np.random.choice(len(pixels), K, replace=False)]
    
    for i in range(max_iter):
        ### ここから課題3: K-means法を実装してください
        
        ### ==== 距離計算 ====
        dists = np.sqrt(np.sum((pixels[:, np.newaxis] - centroids)**2, axis=2))
        labels = np.argmin(dists, axis=1)
        
        ## ==== 更新 ====
        new_centroids = np.empty_like(centroids)
        for k in range(K):
            cluster_pixels = pixels[labels == k]
            
            if cluster_pixels.size > 0:
                new_centroids[k] = cluster_pixels.mean(axis=0)
            else:
                new_centroids[k] = centroids[k]
        
        ## ==== 収束 ====
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    
    ### ここまで課題3
    return labels, centroids

### k-meansのクラスタリング結果から画像に再構成する関数
### ここは修正しないでください！！
def reconstruct_image(labels, centroids, img):
    """クラスタリング結果から画像を再構成する関数"""
    h, w, c = img.shape
    segmented_pixels = centroids[labels].astype(np.uint8)
    return segmented_pixels.reshape(h, w, c)

cam = cv2.VideoCapture(0)   #macの場合はiPhoneに繋がることがあります。適宜数値を切り替えてください。
key = -1
while True:
    K = 10  # K-meansのクラスタ数
    _, img = cam.read()
    
    """
    #画像サイズを1/4にするコードです。処理が重い場合は、これで少し軽くなります。
    size = (img.shape[1]//2, img.shape[0]//2)
    img = cv2.resize(img, size)
    """
    
    if key == int(ord('q')):
        break
    elif key == int(ord('1')):
        img = gray(img)
    elif key == int(ord('2')):
        img = binary(img)
    elif key == int(ord('3')):
        img = negative(img)
    elif key == int(ord('4')):
        img = rotation(img)
    elif key == int(ord('5')):
        kernel = averaging_kernel(ksize=(5,5))    #カーネルサイズを変えると...?
        img = convolve(img, kernel)
    elif key == int(ord('6')):
        img = rgb(img)
    elif key == int(ord('7')):
        img = hsv(img)
    elif key == int(ord('8')):
        labels, centroids = kmeans(img, K, max_iter=5)
        img = reconstruct_image(labels, centroids, img)
    else:
        pass
    cv2.imshow('Frame', img)
    input = cv2.waitKey(1)
    if input == -1:
        pass
    else:
        key = input
cam.release()
cv2.destroyAllWindows()