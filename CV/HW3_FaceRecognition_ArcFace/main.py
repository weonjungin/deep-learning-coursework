import os
import cv2
import numpy as np
import shutil
from sklearn.metrics.pairwise import cosine_similarity
import insightface


# 설정
TARGET_DIR = "C:/users/catholic/Downloads/data/target"
CELEB_DIR = "C:/Users/Catholic/Downloads/data/celeb"
OUTPUT_DIR = "C:/users/catholic/Downloads/data/output"
CACHE_DIR = "C:/users/catholic/Downloads/data/cache"


# 코사인 유사도 임계값 수정하기!
SIMILARITY_THRESHOLD = 0.9


os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ArcFace 모델 불러오기
model = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
model.prepare(ctx_id=0)


# 얼굴 임베딩을 계산하는 함수
def get_embedding(img_path, use_cache=True):
    img_name = os.path.basename(img_path)
    cache_path = os.path.join(CACHE_DIR, img_name + ".npy")

    # 캐시가 있다면 캐시된 임베딩을 반환
    if use_cache and os.path.exists(cache_path):
        return np.load(cache_path)

    # 이미지 읽기
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(f"이미지 읽기 실패: {img_path}")
        return None

    faces = model.get(img)
    if len(faces) == 0:
        print(f"[!] 얼굴 없음: {img_path}")
        return None

    # 첫 번째 얼굴만 사용 (여러 얼굴이 있을 경우 첫 번째 얼굴을 사용)
    emb = faces[0].embedding
    if use_cache:
        np.save(cache_path, emb)  # 캐시에 저장
    return emb


# 타겟 얼굴 임베딩 계산
def get_target_embedding():
    embeddings = []
    for fname in os.listdir(TARGET_DIR):
        img_path = os.path.join(TARGET_DIR, fname)
        emb = get_embedding(img_path)
        if emb is not None:
            embeddings.append(emb)
    if len(embeddings) == 0:
        raise RuntimeError("타겟 얼굴 임베딩을 생성할 수 없습니다.")
    return np.mean(embeddings, axis=0, keepdims=True)


# 타겟 얼굴이 이미지에 포함된 경우를 확인하는 함수
def is_target_face_in_image(img_path, target_embedding):
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    faces = model.get(img)
    if len(faces) == 0:
        return False

    for face in faces:
        emb = face.embedding.reshape(1, -1)
        similarity = cosine_similarity(emb, target_embedding)[0][0]
        if similarity > (1 - SIMILARITY_THRESHOLD):
            return True
    return False


# 이미지를 처리하고 타겟 이미지들을 찾아서 복사하는 함수
def find_and_copy_matches():
    # 타겟 얼굴 임베딩을 먼저 계산
    target_embedding = get_target_embedding()

    celeb_names = set()
    for fname in os.listdir(CELEB_DIR):
        if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            name = fname.split("_")[0]  # 이름 추출
            celeb_names.add(name)

    # 각 셀럽 이름에 대해 이미지를 찾아서 타겟 얼굴과 일치하는지 확인
    for name in celeb_names:
        print(f"\n처리 중: {name}")
        for fname in os.listdir(CELEB_DIR):
            if not fname.startswith(name):
                continue
            img_path = os.path.join(CELEB_DIR, fname)
            if is_target_face_in_image(img_path, target_embedding):
                shutil.copy(img_path, os.path.join(OUTPUT_DIR, fname))  # 일치하는 이미지 복사
                print(f"복사됨: {fname}")



# 실행
if __name__ == "__main__":
    find_and_copy_matches()
