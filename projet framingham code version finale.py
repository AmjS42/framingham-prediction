# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 09:35:12 2025

@author: etudiant
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,roc_curve
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
import torch.nn as nn
import torch.optim as optim
import pickle

# 1 IMPORTER LES DONNEES

donnéesFramingham = pd.read_csv('https://www.dropbox.com/scl/fi/t831v409v5l8glgg5k143/framingham.csv?rlkey=dldnwwtic4om82lqrm4jmtlsn&dl=1')
# print(donnéesFramingham.head()) pour voir tableau


# 2 REMP DONNEES MANQUANTES PAR DONNEES FACTICES 

donnéesFramingham = donnéesFramingham.dropna(subset = ['TenYearCHD'])#dropna supprime valeurs manquantes (ici dans col TenYearCHD !t). Pr supprimer col ac valeurs manquantes on fait : donnéesFramingham.dropna(axis=1, how='any') (any => on suppr si au moins 1 valeur manque)
colonnes_qtés = ['age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
for col in colonnes_qtés :
  donnéesFramingham[col]=  donnéesFramingham[col].fillna(donnéesFramingham[col].mean())# fillna remplace valeurs manquantes
colonnes_cat = ['male', 'education', 'currentSmoker', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes']
for col in colonnes_cat :
   donnéesFramingham[col]= donnéesFramingham[col].fillna(donnéesFramingham[col].mode()[0]) # donnéesFramingham[col]=... pr modifier original et pas une copie temporaire. [0] parce que mod() retourne une series et pas une valeur

# 3 PARTITIONNER LES DONNEES

X = donnéesFramingham.drop(['TenYearCHD'], axis = 1) # si axis = 1 on agit sur col si = 0 on agit sur lignes
y = donnéesFramingham['TenYearCHD']

X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
#stratify = y pour que prop des labels (0/1) soient les mêmes ds lot train /val


#4 PREPARER LES DONNEES

variables_quantitatives = ['age', 'cigsPerDay', 'totChol','sysBP', 'diaBP','BMI','heartRate', 'glucose']
variables_catégorielles = X_train.columns.difference(variables_quantitatives).tolist() 
#tolist() crée la liste (des variables catégorielles)

preprocesseur = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), variables_quantitatives), 
        ('cat', OneHotEncoder(), variables_catégorielles)
    ])
# columnTransformer() : on fait des ac° diff sur diff col et on rassemble le tout dans un tableau np
# transformers[]: la liste des transfo qu'on fait


# 5 REGLER PB DES DONNEES DESEQUILIBREES (pas assez de malades ...) => créer des malades avec SMOTE

X_train_preprocessed =  preprocesseur.fit_transform(X_train)

pca = PCA(n_components = 2)
pca.fit(X_train_preprocessed) # PCA pred ttes les col de X_train et crée (2 ici) col qui capturent le + de variance(diversité) des données)(dc fait best résumé ac un matrice NumPy à 2 colonnes qui représentent des combi linéaires des col d'origines
X_reduit = pca.transform(X_train_preprocessed)

plt.figure(figsize =(8,6))
plt.scatter(X_reduit[y_train == 0, 0], X_reduit[y_train ==0, 1],alpha = 0.5,label = 'Non malade(0)', color = "blue" ) # alpha = transparence
plt.scatter(X_reduit[y_train == 1, 0], X_reduit[y_train == 1, 1], alpha=0.5, label='Malade (1)', color='red')#scatter crée un nuage de points
plt.title("Nuage de points des individus (avant SMOTE)")
plt.xlabel('Composante principale 1')
plt.ylabel("Composante principale 2")
plt.legend()
plt.grid(True)#pour mettre une grille
plt.show()

smote = SMOTE(random_state =42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_preprocessed,y_train)


X_resume =pca.transform(X_train_resampled)

nb_originaux_malades = np.sum(y_train == 1)
indices_malades_apres = np.where(y_train_resampled == 1)[0]
indices_malades_synthetiques = indices_malades_apres[nb_originaux_malades:]

plt.figure(figsize =(8,6))

plt.scatter(X_reduit[y_train == 0, 0], X_reduit[y_train == 0, 1], alpha=0.5, label="Non malade (0) - original", color="blue")
plt.scatter(X_reduit[y_train == 1, 0], X_reduit[y_train == 1, 1], alpha=0.5, label="Malade (1) - original", color="red")

plt.scatter(X_resume[indices_malades_synthetiques, 0], X_resume[indices_malades_synthetiques, 1],
            alpha=0.2, label="Malade (1) - synthétique", color="orange")

plt.grid(True)
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.title("Nuage de points des individus (après SMOTE)")
plt.show()

# 6 FAIRE DES MINI BATCH ET CONFIG DEVICE

device = 'cuda' if torch.cuda.is_available() else 'cpu'

X_train_transformé =torch.as_tensor(X_train_resampled).float().to(device)
X_val_transformé =torch.as_tensor( preprocesseur.transform(X_val)).float().to(device)

y_train_tensor = torch.as_tensor(y_train_resampled.values).float().to(device) #.values pour forcer conversion en NumPy array (à faire si valeurs mélangées à d'autres types)
y_val_tensor = torch.as_tensor(y_val.values).float().to(device)

train_dataset =TensorDataset(X_train_transformé,y_train_tensor)
val_dataset = TensorDataset(X_val_transformé,y_val_tensor)

train_loader = DataLoader (train_dataset,batch_size = 64, shuffle = True)
val_loader = DataLoader(val_dataset,batch_size=64)

# 7 CONFIG LE MODELE

lr = 0.1
loss_fn = nn.BCEWithLogitsLoss()
torch.manual_seed(42)
model_encodeur = nn.Sequential(nn.Linear(24,20),nn.ReLU(),nn.Linear(20,16),nn.ReLU(), nn.Linear(16,12),nn.ReLU())
torch.manual_seed(42)
model_classifieur = nn.Sequential(nn.Linear(12,9),nn.ReLU(), nn.Linear(9,6),nn.ReLU(), nn.Linear(6,3), nn.Linear(3,1))#pas besoin d'utiliser nn.Sigmoid si on ut BCEWithLogitLoss() (c'est fait en interne) !
optimizer = optim.SGD(list(model_encodeur.parameters())+list(model_classifieur.parameters()),lr=lr)

# 8 CONSTRUIRE LA CLASSE

class encodeur_et_classifieur :
    
    def __init__ (self, model_encodeur,loss_fn,optimizer,model_classifieur, preprocesseur):
        self.model_encodeur = model_encodeur
        self.model_classifieur = model_classifieur
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model_encodeur.to(self.device)
        self.model_classifieur.to(self.device)
        self.val_data = None
        self.train_data = None
        self.train_fn = self.make_train_step_fn()
        self.val_fn = self.make_val_step_fn()
        self.preprocesseur = preprocesseur
        self.n_tot_epochs = 0
        self.losses = []
        self.val_losses = []
        
        self.liste_pred_classifieur = []
        self.liste_result_attendu_classifieur = []
        
        
    def train_or_val_loader (self, train_loader, val_loader=None) :
        self.train_loader = train_loader
        self.val_loader = val_loader
        
    def make_evaluation_model(self,y_test,y_pred_label):
        accuracy = accuracy_score(y_test,y_pred_label)
        precision = precision_score(y_test,y_pred_label)
        recall = recall_score(y_test,y_pred_label)
        f1 = f1_score(y_test,y_pred_label)
        roc_auc = roc_auc_score(y_test,y_pred_label)
        matrice_conf = confusion_matrix(y_test,y_pred_label)
        return accuracy,precision,recall,f1,roc_auc,matrice_conf
        
    def make_train_step_fn(self):
        def perform_train_step_fn(x,y):
            self.model_encodeur.train() 
            prediction_encodeur =self.model_encodeur(x)
            self.model_classifieur.train()
            prediction_classifieur = self.model_classifieur ( prediction_encodeur)
            loss = self.loss_fn(prediction_classifieur,y)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            return loss.item()
        return perform_train_step_fn
    
    def make_val_step_fn (self) :
        def perform_val_step_fn(x,y):
            self.model_encodeur.eval()
            with torch.no_grad() :
                prediction_encodeur =self.model_encodeur(x)
                
            self.model_classifieur.eval()
            with torch.no_grad():
                prediction_classifieur = self.model_classifieur ( prediction_encodeur) 
                
            loss = self.loss_fn(prediction_classifieur,y)
            self.liste_pred_classifieur += [prediction_classifieur]
            self.liste_result_attendu_classifieur += [y]
            
            return loss.item()
        return perform_val_step_fn
        
    def mini_batch(self, validation = False):
        if validation :
            data_loader = self.val_loader
            step_fn = self.val_fn
        else :
            data_loader = self.train_loader
            step_fn = self.train_fn
        
        mini_batch_losses =[]
        for feature,label in data_loader :
            feature= feature.to(self.device)
            label = label.unsqueeze(1).to(self.device) #unsqueeze pour changer dim label ([16] en [16,1]) pour que compatible ac sortie du classifieur (dim [16,1]). Sinon nn.BCEWithLogitsLoss() marche pas.
            mini_batch_loss=step_fn(feature,label)
            mini_batch_losses.append( mini_batch_loss)
        return np.mean(mini_batch_losses)
           
    def train(self, n_epochs):
        for n in range (n_epochs):
            self.n_tot_epochs += 1
            self.liste_pred_classifieur = []
            self.liste_result_attendu_classifieur = []
            loss = self.mini_batch(validation = False)
            self.losses.append(loss)
            
            with torch.no_grad():
                val_loss = self.mini_batch(validation = True)
                self.val_losses.append(val_loss)
                y_val_proba = torch.sigmoid(torch.cat(self.liste_pred_classifieur)).cpu().numpy()
                y_true = torch.cat(self.liste_result_attendu_classifieur).cpu().numpy() #torch.cat() concatène tous les tenseurs batch par batch ; il faut convertir en array pr pouvoir calc scores ensuite
                y_pred_label = y_val_proba.round() #torch.sigmoid() pour transformer logits en proba;.round() pr donner un pred binaire (0 ou 1)
                
        return self.losses, self.val_losses,y_val_proba, y_true, y_pred_label
                   
    def courbe_ROC(self, y_val_true, y_val_proba):
        fpr, tpr, _ = roc_curve(y_val_true, y_val_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc_score(y_val_true, y_val_proba):.3f})", color='blue')
        plt.plot([0, 1], [0, 1], 'k--', label='Hasard (AUC = 0.5)', color='red')
        plt.xlabel('Taux de Faux Positifs (1 - Spécificité)')
        plt.ylabel('Taux de Vrais Positifs (Recall)')
        plt.title("Courbe ROC sur l'ensemble de validation")
        plt.legend()
        plt.grid(True)
        plt.show()  
            
    def prediction(self,x):
        self.model_encodeur.eval()
        self.model_classifieur.eval()
        colonnes_cat = ['male', 'education', 'currentSmoker', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes']
        colonnes_qtés = ['age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
        for col in colonnes_qtés :
            x[col] = x[col].fillna(x[col].mean())
        for col in colonnes_cat :
            x[col] = x[col].fillna(x[col].mode()[0])
        x_preprocessed = self.preprocesseur.transform(x)
        x_tensor = torch.as_tensor(x_preprocessed).float().to(self.device)
        with torch.no_grad() :
            prediction_encodeur =self.model_encodeur(x_tensor)
            prediction_classifieur = self.model_classifieur ( prediction_encodeur)
        self.model_encodeur.train()
        self.model_classifieur.train()
        return prediction_encodeur, prediction_classifieur
    
    def save(self, filename):
        saved_info = {'model_encodeur_state_dict' : self.model_encodeur.state_dict(),
                     'model_classifieur_state_dict' : self.model_classifieur.state_dict(),
                     'optimizer_state_dict' : self.optimizer.state_dict(),
                     'nb_epochs_faites' : self.n_tot_epochs,
                     'losses' : self.losses,
                     'val_losses' : self.val_losses,
                     'preprocesseur' : self.preprocesseur
                     }
        torch.save(saved_info, filename,pickle_module=pickle) # rq pickle est utilisé par défaut dc pickle_module=pickle optionnel
         
    def load(self,filename):
        saved_info = torch.load(filename)
        self.model_encodeur.load_state_dict(saved_info['model_encodeur_state_dict'])#load_state_dict(saved_info['model_encodeur_state_dict']) remplace tous les param du modèle par ceux contenus ds dico sauvegardé
        self.model_classifieur.load_state_dict(saved_info['model_classifieur_state_dict'])
        self.optimizer.load_state_dict(saved_info['optimizer_state_dict'])
        self.n_tot_epochs = saved_info['nb_epochs_faites']
        self.losses = saved_info['losses']
        self.val_losses = saved_info['val_losses']
        self.preprocesseur = saved_info['preprocesseur']
        
        self.model_encodeur.train()
        self.model_classifieur.train()
        
    def fixer_graine(self):
        torch.backends.cudnn.deterministic=True #cuDNN = biblio NVIDIA d'opé rapides qd GPU ut
        torch.backends.cudnn.benchmark=False
        torch.manual_seed(42)
        np.random.seed(42)     
        
model = encodeur_et_classifieur(model_encodeur,loss_fn,optimizer,model_classifieur, preprocesseur)
model.train_or_val_loader(train_loader, val_loader)     
model.fixer_graine()
losses, val_losses,y_val_proba, y_true, y_pred_label = model.train(n_epochs = 200)   
accuracy, precision, recall, f1, roc_auc, matrice_conf = model.make_evaluation_model(y_true, y_pred_label)
model.courbe_ROC( y_true, y_val_proba)
print("Résultats finaux :")
print(f"Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}, ROC AUC: {roc_auc:.3f}")
print("Matrice de confusion :")
print(matrice_conf)
print("seuil = 0.5" )

plt.plot(model.losses, label='Training Loss')
plt.plot(model.val_losses, label='Validation Loss')
plt.legend()
plt.title("Courbes des pertes")
plt.show()
