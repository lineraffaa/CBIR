import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans, vq
import gc




def sift(c):
    if c is None or c.size == 0:
        return None
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    s = cv2.SIFT_create()
    _, descriptors = s.detectAndCompute(gray, None)
    return descriptors


def gerarregioessliding(img):
    regioes = []

    tamanhos = [(64, 64), (128, 128), (256, 256)]
    step = 64

    for (winw, winh) in tamanhos:
        for y in range(0, img.shape[0] - winh + 1, step):
            for x in range(0, img.shape[1] - winw + 1, step):

                janela = img[y:y+winh, x:x+winw]

                if janela.size == 0:
                    continue

                gray = cv2.cvtColor(janela, cv2.COLOR_BGR2GRAY)

                # remove fundo muito liso
                if np.var(gray) < 50:
                    continue

                # verifica bordas/estrutura
                edges = cv2.Canny(gray, 100, 200)
                densidade = np.sum(edges > 0) / edges.size

                if densidade < 0.01:
                    continue

                # região candidata a objeto
                regioes.append((x, y, x+winw, y+winh))

    return regioes

def calculariou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interw = max(0, xB - xA)
    interh = max(0, yB - yA)
    areainter = interw * interh

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    areauniao = areaA + areaB - areainter

    if areauniao == 0:
        return 0

    return areainter / areauniao


def normalizar_box(box, largura, altura):
    x1, y1, x2, y2 = box
    return (
        x1 / largura,
        y1 / altura,
        x2 / largura,
        y2 / altura
    )


if __name__ == "__main__":

    pasta = "/content/imgs"
    querys = "/content/imgs2"

    extensoes = (".jpg", ".jpeg", ".png")

    arquivos  = [f for f in os.listdir(pasta) if f.lower().endswith(extensoes)]
    arquivosquery = [f for f in os.listdir(querys) if f.lower().endswith(extensoes)]
    print(f"Total de imagens: {len(arquivos)}")

    # ─── INDEXAÇÃO ──────────────────────────────────────
    descriptors = []
    db = []


    for nome in arquivos:
        caminho = os.path.join(pasta, nome)
        img = cv2.imread(caminho)

        if img is None:
            continue

        regioesd = []

        regioes = gerarregioessliding(img)


        for (x1, y1, x2, y2) in regioes:

            #cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            janela = img[y1:y2, x1:x2]
            Timg, Timg2 = img.shape[:2]

            if janela.size == 0:
                continue

            des = sift(janela)
           # print(s)
           # print(s)

            if des is None or len(des) == 0:
                continue


            regioesd.append((des, caminho, (x1, y1, x2, y2)))


      #  cv2.imshow("Regioes candidatas", img_debug)
       # cv2.waitKey(0)
        #cv2.destroyAllWindows()

        if len(regioesd) > 0:

            db.append((caminho,nome,Timg,Timg2,regioesd))


for nome in arquivosquery:
        caminho = os.path.join(querys, nome)
        img = cv2.imread(caminho)
        lista = []
        queryvetor = sift(img)

        queryTransposta = queryvetor.T

        alturaquery,larguraquery = img.shape[:2]

        regiaoquery = (0,0,larguraquery,alturaquery)

        regiaoqueryn = normalizar_box(regiaoquery, larguraquery, alturaquery)


        for caminhoi, nomei,Timg,Timg2, regiaoed in db:
            melhorscoreI = 0
            melhorregiaoI = None
            melhoriou = 0

            for caracteristica, caminho, regiao in regiaoed:

                produtoescalar = np.matmul(caracteristica,queryTransposta)


                imgg = np.linalg.norm(caracteristica, axis=1).reshape(-1,1)

                query = np.linalg.norm(queryvetor,axis=1).reshape(1,-1)

                similaridade = produtoescalar/(imgg*query+1e-6)


                melhorporquery = np.max(similaridade,axis=0)


                bons =  melhorporquery[melhorporquery > 0.70]


                if len(bons) == 0:
                    score = 0
                else:
                      percentual = len(bons)/len(queryvetor)
                      score = np.mean(bons)*100 + percentual*50



            #    if score > melhorscoreI:
             #       melhorscoreI = score
              #      melhorregiaoI = regiao

                regi = normalizar_box(regiao, Timg2, Timg)
                iou = calculariou(regiaoqueryn, regi)
                scoreiou = score * 0.7 + (iou*100) * 0.3

                if scoreiou > melhorscoreI:
                    melhorscoreI = scoreiou
                    melhorregiaoI = regiao
                    melhoriou = iou

            lista.append((melhorscoreI,nomei, melhorregiaoI,melhoriou))

        lista = sorted(lista, key=lambda x: x[0], reverse=True)

        scoret, nomet, regiaot, iout = lista[0]

        print("\nQuery:", nome)
        print(lista[:5])

        for scoret, nomet, regiaot, iout in lista[:5]:
            imgresultado = cv2.imread(os.path.join(pasta, nomet))

            x1, y1, x2, y2 = regiaot

            cv2.rectangle(imgresultado, (x1, y1), (x2, y2), (0, 255, 0), 3)

            plt.imshow(cv2.cvtColor(imgresultado, cv2.COLOR_BGR2RGB))
            plt.title(f"Imagem: {nomet} | Score: {scoret:.2f} | IoU: {iout:.4f}")
            plt.axis("off")
            plt.show()

        