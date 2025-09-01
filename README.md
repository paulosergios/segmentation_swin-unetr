# Cardiac MRI Segmentation — Swin-UNETR

Este repositório apresenta uma implementação de um pipeline para segmentação de imagens de ressonância magnética cardíaca (Cardiac MRI) utilizando a arquitetura **Swin-UNETR**, proposta no contexto de *Vision Transformers* aplicados à área médica e disponibilizada no framework [MONAI](https://monai.io/).

A motivação principal deste trabalho é explorar o uso de modelos baseados em Transformers para tarefas de segmentação biomédica, em especial na análise do coração humano, onde a precisão na delimitação de estruturas como ventrículos e miocárdio é fundamental tanto para avaliação clínica quanto para pesquisa científica.

## Descrição geral

- **Arquitetura:** Swin-UNETR, que combina representações hierárquicas de Transformers com um decodificador estilo U-Net.
- **Objetivo:** segmentação de estruturas cardíacas em exames de RM, visando avaliação quantitativa (métricas como Dice e IoU) e reprodutibilidade do pipeline.
- **Escopo:** este repositório está preparado para permitir treinamento, validação e predição sobre volumes 3D, além de suportar reconstruções em 4D quando os dados do paciente incluem múltiplos frames temporais.

## Relevância acadêmica

A análise automática de imagens médicas é uma linha de pesquisa em constante expansão. O uso de **Transformers** para segmentação cardíaca representa um avanço frente a arquiteturas convolucionais clássicas (como a U-Net 3D), por possibilitar:
- maior capacidade de modelagem de dependências de longo alcance,
- aprendizado contextual em múltiplas escalas,
- potencial de generalização em cenários clínicos heterogêneos.

Os experimentos conduzidos com este pipeline podem ser utilizados para:
1. comparar desempenho entre modelos treinados do zero e modelos inicializados com pesos pré-treinados;
2. avaliar a robustez do Swin-UNETR em dados cardíacos específicos;
3. subsidiar discussões acadêmicas em dissertações, teses ou artigos científicos na área de processamento de imagens médicas.

## Estrutura do repositório

O projeto inclui:
- Definição do modelo (`model_transformer.py`);
- Script de treinamento supervisionado (`train_transformer.py`);
- Scripts de predição e reconstrução temporal;
- Rotinas para cálculo de métricas quantitativas e análise estatística.

## Considerações finais

Este repositório foi desenvolvido com fins acadêmicos, de modo a servir como base para experimentação em segmentação cardíaca com Transformers. Sugere-se que pesquisadores utilizem checkpoints pré-treinados do MONAI/Hugging Face para realizar *fine-tuning* em seus próprios dados, a fim de explorar o ganho de desempenho em cenários práticos.
