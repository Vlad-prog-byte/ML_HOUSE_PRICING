## Цель
Изучить DNN


## Попробуем модель из двух слоев

```json
    "model": {
        "name": "dnn",
        "parameters": {
            "seed": 42,
            "epochs": 40,
            "hidden_layers": [
                {
                    "units": 32
                },
                {
                    "units": 32
                }
            ]
        },
        "optimizer": {
            "name": "SGD",
            "parameters": {
                "lr": 0.003
            }
        }
    }
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.276311 |  0.242212 |  0.304903 |  0.261168 |  0.253285 |     0.267576 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* двухслойная модель с 32 нейронами на каждом слое
<img src="./losses_1.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
* Теперь увеличим количество нейронов в двухслойной моделе до 64 в каждом соответственно

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.252917 |  0.222185 |  0.322565 |  0.257861 |  0.246953 |     0.260496 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* двухслойная модель с 64 нейронами на каждом слое
<img src="./losses_2.png" alt="Architecture diagram">


Видно что линии потерь дольше держатся рядом с собой с увеличение количества нейронов.\
Попробуем увеличить еще в два раза

* Увеличим еще раз в два раза
* двухслойная модель с 128 нейронами на каждом слое
<img src="./losses_3.png" alt="Architecture diagram">

* Видим, что модель начала расходиться больше нейронов не надо.\
## Начнем экспериментировать с количеством слоев

```json
    "parameters": {
        "seed": 42,
        "epochs": 40,
        "hidden_layers": [
            {
                "units": 64
            },
            {
                "units": 64
            },
            {
                "units": 64
            }
        ]
    },
    "optimizer": {
        "name": "SGD",
        "parameters": {
            "lr": 0.003
        }
    }
```


```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.234026 |  0.208772 |  0.305619 |   0.25339 |  0.229654 |     0.246292 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* трехслойная модель с 64 нейронами на каждом слое
<img src="./losses_4.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
<br>
<br>
<br>
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.202072 |  0.186763 |  0.314223 |  0.232844 |  0.224752 |     0.232131 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* четырехслойная модель с 64 нейронами на каждом слое
<img src="./losses_5.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
<br>
<br>
<br>
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.174928 |  0.154083 |  0.278292 |  0.180044 |   0.18409 |     0.194287 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* пятислойная модель с 64 нейронами на каждом слое
<img src="./losses_6.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
<br>
<br>
<br>
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.170502 |  0.150947 |  0.244591 |  0.172467 |  0.158373 |     0.179376 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* шестислойная модель с 64 нейронами на каждом слое
<img src="./losses_7.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
<br>
<br>
<br>
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.193466 |  0.175349 |  0.203907 |  0.194291 |  0.158313 |     0.185065 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* семислойная модель с 64 нейронами на каждом слое
<img src="./losses_8.png" alt="Architecture diagram">
<br>
<br>
<br>
<br>
<br>
<br>
<br>
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.167946 |  0.148944 |   0.20622 |  0.167643 |  0.141747 |       0.1665 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* Попробуем увеличить количество эпох. при увеличении до 80 эпох модель становится лучше. при увеличении до 120 линии  train и val начинают рассходиться
* семислойная модель с 64 нейронами на каждом слое с 80 эпохами
<img src="./losses_9.png" alt="Architecture diagram">

## Теперь добавим нормализацию к нашей текущей модели

```json
"model": {
    "name": "dnn",
    "parameters": {
        "seed": 42,
        "epochs": 80,
        "hidden_layers": [
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            },
            {
                "units": 64, "batch_norm": true
            }
        ]
    },
    "optimizer": {
        "name": "SGD",
        "parameters": {
            "lr": 0.003
        }
    }
}
```
<br>
<br>

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.351062 |  0.324529 |  0.410094 |  0.389544 |  0.345097 |     0.364065 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* семислойная модель с 64 нейронами и batchNorm на каждом слое с 80 эпохами
<img src="./losses_10.png" alt="Architecture diagram">


* Я попробовал разные комбинации с BatchNorm, увеличивал эпохи но результат менялся максимум до  0.26... 

## BatchNorm
```json
"model": {
        "name": "dnn",
        "parameters": {
            "seed": 42,
            "batch_size": 70,
            "epochs": 160,
            "hidden_layers": [
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                },
                {
                    "units": 64, "dropout": 0.3
                }
            ]
        },
        "optimizer": {
            "name": "SGD",
            "parameters": {
                "lr": 0.003
            }
        }
},
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.259392 |  0.234169 |  0.246741 |  0.265641 |  0.244295 |     0.250047 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
<img src="./losses_11.png" alt="Architecture diagram">


* попробовал такую архитектуру

```json
"hidden_layers": [
    {
        "units": 64
    },
    {
        "units": 64,
    },
    {
        "units": 64,
    },
    {
        "units": 64,
    },
    {
        "units": 64,
    },
    {
        "units": 64
    },
    {
        "units": 64,
    }
]
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.414098 |   0.40218 |  0.397742 |  0.424226 |  0.385453 |      0.40474 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
<img src="./losses_12.png" alt="Architecture diagram">


* Почитал эвристики для  DropOut и увидел, что лучше их ставить в середине и указать вероятность удаления около 0.1 - 0.2. Так и сделаем

```json
    "model": {
        "name": "dnn",
        "parameters": {
            "seed": 42,
            "batch_size": 70,
            "epochs": 160,
            "hidden_layers": [
                {
                    "units": 64
                },
                {
                    "units": 64
                },
                {
                    "units": 64, "dropout": 0.2
                },
                {
                    "units": 64, "dropout": 0.2
                },
                {
                    "units": 64, "dropout": 0.2
                },
                {
                    "units": 64
                },
                {
                    "units": 64
                }
            ]
        },
        "optimizer": {
            "name": "SGD",
            "parameters": {
                "lr": 0.003
            }
        }
    },
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.184268 |   0.15727 |  0.191393 |  0.185261 |  0.145459 |      0.17273 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_13.png" alt="Architecture diagram">

* Я хочу попробовать увеличить количество эпох, кажется, что нужно чуть больше времени для улучшения результата. Количество эпох теперь будет 300

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.170737 |  0.142523 |  0.189791 |  0.168787 |  0.130153 |     0.160398 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
<img src="./losses_14.png" alt="Architecture diagram">

* Видно, что линии начинают расходиться где-то у 250 эпох.

* Увеличим количество нейронов в слоях, где используется dropout  и сделаем  dropout 0.1

```json
    "hidden_layers": [
        {
            "units": 64
        },
        {
            "units": 64
        },
        {
            "units": 128, "dropout": 0.1
        },
        {
            "units": 128, "dropout": 0.1
        },
        {
            "units": 128, "dropout": 0.1
        },
        {
            "units": 64
        },
        {
            "units": 64
        }
    ]
}
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.149787 |  0.129757 |  0.173502 |  0.142685 |   0.12125 |     0.143396 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_15.png" alt="Architecture diagram">

* Модель стала лучше, но есть расхождение. попробуем dropout 0.2

```json
    "hidden_layers": [
        {
            "units": 64
        },
        {
            "units": 64
        },
        {
            "units": 128, "dropout": 0.2
        },
        {
            "units": 128, "dropout": 0.2
        },
        {
            "units": 128, "dropout": 0.2
        },
        {
            "units": 64
        },
        {
            "units": 64
        }
    ]

```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.156229 |   0.13142 |  0.171588 |  0.149431 |  0.121118 |     0.145957 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_16.png" alt="Architecture diagram">

* После этого я попробовал поиграться с количеством нейронов в свободных слоях от dropout. Результаты лучше не стали


## Перейдем к подбору функции активации

### Sigmoid

```json
    "model": {
        "name": "dnn",
        "parameters": {
            "seed": 42,
            "batch_size": 70,
            "epochs": 80,
            "hidden_layers": [
                {
                    "units": 64, "activation_name": "Sigmoid"
                },
                {
                    "units": 64, "activation_name": "Sigmoid"
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "Sigmoid"
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "Sigmoid"
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "Sigmoid"
                },
                {
                    "units": 64, "activation_name": "Sigmoid"
                },
                {
                    "units": 64, "activation_name": "Sigmoid"
                }
            ]
        },
        "optimizer": {
            "name": "SGD",
            "parameters": {
                "lr": 0.003
            }
        }
    }
```


*  в результате я получил огромнейшие разбросы
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.432552 |  0.396297 |  0.375757 |  0.420668 |  0.368389 |     0.398733 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_17.png" alt="Architecture diagram">


* Прочитав информацию в интернете, я узнал, что проблема может быть вызвана большими входными цифрами перед функциями активацией из-за чего ее градиент равен нулю, обучения получается так такого нет. Добавим BatchNorm во все слои кроме последнего

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.196609 |  0.177692 |  0.181471 |  0.195377 |  0.161484 |     0.182527 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

И это всего за 80 эпох, до этого мне нужно было 400.

<img src="./losses_18.png" alt="Architecture diagram">

* Для интереса я увеличу количество эпох до 200

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.188302 |  0.171236 |  0.182209 |  0.182534 |  0.153053 |     0.175467 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
<img src="./losses_19.png" alt="Architecture diagram">

Как оказалось это не дало сильного результата)

### tanh

```json
    "hidden_layers": [
        {
            "units": 64, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 64, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 128, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 128, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 128, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 64, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 64, "activation_name": "Tanh"
        }
    ]


    "optimizer": {
        "name": "SGD",
        "parameters": {
            "lr": 0.01
        }
    }
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.175823 |   0.19298 |  0.183405 |  0.183788 |  0.183628 |     0.183925 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
<img src="./losses_20.png" alt="Architecture diagram">


* Я перепробовал много разных комбинаций и эта была самая лучшая
```json
"parameters": {
    "seed": 42,
    "batch_size": 70,
    "epochs": 160,
    "hidden_layers": [
        {
            "units": 64, "activation_name": "Tanh"
        },
        {
            "units": 180, "activation_name": "Tanh",  "batch_norm": true
        },
        {
            "units": 180, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 180, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 180, "dropout": 0.2, "activation_name": "Tanh", "batch_norm": true
        },
        {
            "units": 180, "activation_name": "Tanh",  "batch_norm": true
        },
        {
            "units": 64, "activation_name": "Tanh"
        }
    ]
}


"optimizer": {
    "name": "SGD",
    "parameters": {
        "lr": 0.01
    }
}
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.172848 |  0.166355 |  0.175728 |  0.172762 |  0.140717 |     0.165682 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_21.png" alt="Architecture diagram">


### LeakyReLU

* Я решил не записывать все действия. Сейчас я изменил модель и добавил  Nesterov оптимизатор

```json
"parameters": {
        "seed": 42,
        "batch_size": 70,
        "epochs": 80,
        "hidden_layers": [
            {
                "units": 256, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
            },
            {
                "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 160, "dropout": 0.1, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 64, "activation_name": "Sigmoid"
            }
        ]
},
"optimizer": {
    "name": "SGD",
    "parameters": {
        "lr": 0.003,
        "nesterov": true,
        "momentum": 0.4
    }
}
```


```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.143291 |    0.1211 |  0.182316 |  0.135042 |  0.115302 |      0.13941 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
*Количество эпох 80

<img src="./losses_22.png" alt="Architecture diagram">

* Сейчас я попробую оптимизатор AdamW

```json
        "parameters": {
            "seed": 42,
            "batch_size": 70,
            "epochs": 80,
            "hidden_layers": [
                {
                    "units": 256, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
                },
                {
                    "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 160, "dropout": 0.1, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 64, "activation_name": "Sigmoid"
                }
            ]
        },


        "optimizer": {
            "name": "AdamW",
            "parameters": {
                "lr": 0.001,
                "betas": [0.6, 0.6],
                "eps": 1e-8,
                "weight_decay": 0.01
            }
        }
```

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.170284 |  0.131581 |   0.18527 |  0.150921 |  0.113847 |     0.150381 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

<img src="./losses_23.png" alt="Architecture diagram">

* Попробую перебрать признаки


Убрав пару признаков относительно списка выше модель стала лучше

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.156588 |  0.139973 |  0.168086 |  0.135682 |  0.114437 |     0.142953 |
+-----------+-----------+-----------+-----------+-----------+--------------+


    "numeric_columns" :["LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "HeatingQC", "1stFlrSF", "GrLivArea",
        "KitchenQual", "TotRmsAbvGrd", "Fireplaces", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse",
    "AgeFromRemodel", "TotalBath"],
    "categorical_columns" : ["MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtFinType1", "Heating",
        "CentralAir", "Electrical", "Functional", "FireplaceQu",
        "GarageType", "GarageFinish", "SaleType", "SaleCondition",
    "MSSubClass", "HaveGarage", "HaveBasement"],


```


### Использование лучшей модели с лучшим удалением признаков

```json
"parameters": {
        "seed": 42,
        "batch_size": 70,
        "epochs": 80,
        "hidden_layers": [
            {
                "units": 256, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
            },
            {
                "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 160, "dropout": 0.1, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
            },
            {
                "units": 64, "activation_name": "Sigmoid"
            }
        ]
},
"optimizer": {
    "name": "SGD",
    "parameters": {
        "lr": 0.003,
        "nesterov": true,
        "momentum": 0.4
    }
}


"numeric_columns" :["LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "HeatingQC", "1stFlrSF", "GrLivArea",
        "KitchenQual", "TotRmsAbvGrd", "Fireplaces", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse",
    "AgeFromRemodel", "TotalBath"],

"categorical_columns" : ["MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtFinType1", "Heating",
        "CentralAir", "Electrical", "Functional", "FireplaceQu",
        "GarageType", "GarageFinish", "SaleType", "SaleCondition",
    "MSSubClass", "HaveGarage", "HaveBasement"],
```

-   "BsmtExposure", "BsmtFinType2" эти признаки удалил

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.139791 |  0.122254 |  0.188406 |  0.134874 |  0.112566 |     0.139578 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```


## Вывод
 Лучшей моделью оказалась


* KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.139791 |  0.122254 |  0.188406 |  0.134874 |  0.112566 |     0.139578 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.13600

```json
{
    "model": {
        "name": "dnn",
    "parameters": {
            "seed": 42,
            "batch_size": 70,
            "epochs": 80,
            "hidden_layers": [
                {
                    "units": 256, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
                },
                {
                    "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 160, "dropout": 0.1, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 128, "dropout": 0.2, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 64, "activation_name": "LeakyReLU", "activation_params": {"negative_slope": 0.9}, "batch_norm": true
                },
                {
                    "units": 64, "activation_name": "Sigmoid"
                }
            ]
    },
    "optimizer": {
        "name": "SGD",
        "parameters": {
            "lr": 0.003,
            "nesterov": true,
            "momentum": 0.4
        }
    }
    },
    "features_steps": [
        {
            "name": "SimpleFiller",
            "columns": [
                {"column_name":"Electrical", "strategy":"most_frequent"},
                {"column_name":"MSZoning", "strategy":"most_frequent"},
                {"column_name":"BsmtFinSF1", "strategy":"median"},
                {"column_name":"BsmtUnfSF", "strategy":"median"},
                {"column_name":"KitchenQual", "strategy":"most_frequent"},
                {"column_name":"Functional", "strategy":"most_frequent"},
                {"column_name":"GarageArea", "strategy":"median"},
                {"column_name":"SaleType", "strategy":"most_frequent"}
            ]
        },
        {"name": "BldgTypeTransformer"},
        {"name": "FoundationTransformer"},
        {"name": "GarageTypeTransformer"},
        {"name": "ExterCondTransformer"},
        {"name": "HeatingQCTransformer"},
        {"name": "ExterQualTransformer"},
        {"name": "KitchenQualTransformer"},
        {"name": "ElectricalTransformer"},
        {"name": "FunctionalTransformer"},
        {"name": "SaleTypeTransformer"},
        {"name": "SaleConditionTransformer"},
        {
            "name": "FillNANTransformers",
            "columns": [
                {
                    "columns": [
                        "MasVnrType",
                        "BsmtQual",
                        "BsmtExposure",
                        "BsmtFinType1",
                        "BsmtFinType2",
                        "FireplaceQu",
                        "GarageType",
                        "GarageFinish"
                    ]
                }
            ]
        },
        {
            "name": "KNNFiller",
            "columns": [
                {
                    "column_target": "MasVnrArea",
                    "columns_to_matrix": ["GrLivArea","GarageArea","GarageCars","TotalBsmtSF","1stFlrSF","BsmtFinSF1","Fireplaces"],
                    "n_neighbors": 5
                },
                {
                    "column_target": "LotFrontage",
                    "columns_to_matrix": ["1stFlrSF","LotArea", "GrLivArea", "TotalBsmtSF", "Fireplaces", "GarageArea", "GarageCars"],
                    "n_neighbors": 5
                }
            ]
        },
        { "name": "NewFieldsTransformer"}

    ],
    "numeric_columns" :["LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "HeatingQC", "1stFlrSF", "GrLivArea",
        "KitchenQual", "TotRmsAbvGrd", "Fireplaces", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse",
    "AgeFromRemodel", "TotalBath"],
    "categorical_columns" : ["MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtFinType1", "Heating",
        "CentralAir", "Electrical", "Functional", "FireplaceQu",
        "GarageType", "GarageFinish", "SaleType", "SaleCondition",
    "MSSubClass", "HaveGarage", "HaveBasement"],
    "cv": {
        "name": "KFold",
        "parameters": {
            "n_splits": 5,
            "random_state": 42,
            "shuffle": true,
            "zoom_start": 40
        }
    }
}

```