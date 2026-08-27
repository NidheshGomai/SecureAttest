/*
 * ============================================================
 *  SecureAttest — Edge AI Classifier (Auto-Generated)
 * ============================================================
 *
 *  Source Model  : synthetic_tamper_model.joblib (Random Forest)
 *  Exported Tree : Estimator #27
 *  Tree Depth    : 10
 *  Tree Nodes    : 283 (142 leaves)
 *  Tree Accuracy : 93.9%
 *  Full Model Acc: 92.6%
 *
 *  Features (8 floats):
 *    [0] current_ma      — INA226 current draw (mA)
 *    [1] voltage_v       — ADC voltage reading (V)
 *    [2] imu_accel_delta — MPU accelerometer delta (g)
 *    [3] imu_gyro_delta  — MPU gyroscope delta (dps)
 *    [4] temperature_c   — Temperature sensor (°C)
 *    [5] reed_switch     — Reed/tamper loop (1=closed, 0=open)
 *    [6] hash_ok         — Firmware hash (1=valid, 0=tampered)
 *    [7] rf_flag         — RF scanner (1=unauthorized, 0=clean)
 *
 *  DO NOT EDIT — regenerate with:
 *    python ml_models/export_edge_model.py
 * ============================================================
 */

#ifndef SECUREATTEST_EDGE_MODEL_H
#define SECUREATTEST_EDGE_MODEL_H

/* ── Feature Indices ─────────────────────── */
#define FEAT_CURRENT_MA        0   /* current_ma */
#define FEAT_VOLTAGE_V         1   /* voltage_v */
#define FEAT_IMU_ACCEL         2   /* imu_accel_delta */
#define FEAT_IMU_GYRO          3   /* imu_gyro_delta */
#define FEAT_TEMPERATURE       4   /* temperature_c */
#define FEAT_REED_SWITCH       5   /* reed_switch */
#define FEAT_HASH_OK           6   /* hash_ok */
#define FEAT_RF_FLAG           7   /* rf_flag */

/* ── Number of Features ──────────────────── */
#define EDGE_NUM_FEATURES      8

/* ── Class IDs ───────────────────────────── */
#define CLASS_NORMAL                        0   /* Normal Operation */
#define CLASS_ENCLOSURE_BREACH              1   /* Enclosure Breach */
#define CLASS_ROGUE_COMPONENT               2   /* Rogue Component / Electrical Tampering */
#define CLASS_UNAUTHORIZED_MOVEMENT         3   /* Unauthorized Movement */
#define CLASS_FIRMWARE_TAMPERING            4   /* Firmware Tampering */
#define CLASS_UNAUTHORIZED_WIRELESS         5   /* Unauthorized Wireless Signal */
#define EDGE_NUM_CLASSES               6

/* ── Alert Pins (update to match your wiring) ── */
#define BUZZER_PIN                     25
#define ALERT_LED_PIN                  26

/* ── Edge Inference Function ─────────────── */
/**
 * Classify a sensor reading using the on-device decision tree.
 *
 * @param features  Array of 8 floats in the order defined above.
 * @return          Class ID (0 = Normal, nonzero = tamper type).
 */
static inline int edge_classify(float features[EDGE_NUM_FEATURES]) {
    if (features[FEAT_IMU_ACCEL] <= 0.115383f) {
        if (features[FEAT_REED_SWITCH] <= 0.500000f) {
            if (features[FEAT_RF_FLAG] <= 0.500000f) {
                if (features[FEAT_HASH_OK] <= 0.500000f) {
                    if (features[FEAT_IMU_GYRO] <= -0.005215f) {
                        if (features[FEAT_VOLTAGE_V] <= 5.025957f) {
                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                        } else {
                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                        }
                    } else {
                        if (features[FEAT_IMU_ACCEL] <= 0.062815f) {
                            if (features[FEAT_IMU_ACCEL] <= 0.030079f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.030063f) {
                                    if (features[FEAT_TEMPERATURE] <= 27.402505f) {
                                        if (features[FEAT_CURRENT_MA] <= 198.826431f) {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        } else {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_IMU_ACCEL] <= 0.019043f) {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        } else {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_VOLTAGE_V] <= 5.047609f) {
                                    if (features[FEAT_TEMPERATURE] <= 26.858555f) {
                                        if (features[FEAT_CURRENT_MA] <= 204.683678f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    if (features[FEAT_IMU_GYRO] <= 0.007966f) {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                }
                            }
                        } else {
                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                        }
                    }
                } else {
                    if (features[FEAT_IMU_ACCEL] <= 0.044345f) {
                        if (features[FEAT_CURRENT_MA] <= 206.503494f) {
                            if (features[FEAT_IMU_GYRO] <= 0.043865f) {
                                if (features[FEAT_TEMPERATURE] <= 26.513641f) {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_IMU_GYRO] <= 0.019378f) {
                                        if (features[FEAT_CURRENT_MA] <= 199.044228f) {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 0)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_CURRENT_MA] <= 202.138924f) {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        }
                                    }
                                }
                            } else {
                                if (features[FEAT_CURRENT_MA] <= 201.474686f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                }
                            }
                        } else {
                            if (features[FEAT_VOLTAGE_V] <= 4.954885f) {
                                if (features[FEAT_TEMPERATURE] <= 28.460774f) {
                                    if (features[FEAT_TEMPERATURE] <= 28.221881f) {
                                        if (features[FEAT_IMU_ACCEL] <= 0.015071f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_IMU_ACCEL] <= 0.004763f) {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_IMU_ACCEL] <= 0.010516f) {
                                        if (features[FEAT_VOLTAGE_V] <= 5.038895f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_CURRENT_MA] <= 206.547974f) {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 0)
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if (features[FEAT_VOLTAGE_V] <= 4.950660f) {
                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                        } else {
                            if (features[FEAT_VOLTAGE_V] <= 4.970051f) {
                                if (features[FEAT_VOLTAGE_V] <= 4.966327f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                }
                            } else {
                                return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                            }
                        }
                    }
                }
            } else {
                if (features[FEAT_TEMPERATURE] <= 28.189513f) {
                    if (features[FEAT_IMU_GYRO] <= 0.036375f) {
                        if (features[FEAT_VOLTAGE_V] <= 5.024416f) {
                            if (features[FEAT_HASH_OK] <= 0.500000f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.033238f) {
                                    if (features[FEAT_TEMPERATURE] <= 28.068155f) {
                                        if (features[FEAT_CURRENT_MA] <= 204.958565f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_TEMPERATURE] <= 28.167907f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_IMU_ACCEL] <= 0.037248f) {
                                    if (features[FEAT_CURRENT_MA] <= 191.000023f) {
                                        if (features[FEAT_IMU_ACCEL] <= 0.021357f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_IMU_GYRO] <= 0.005948f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    if (features[FEAT_CURRENT_MA] <= 191.749954f) {
                                        return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_VOLTAGE_V] <= 5.010018f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    }
                                }
                            }
                        } else {
                            if (features[FEAT_HASH_OK] <= 0.500000f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.028537f) {
                                    if (features[FEAT_VOLTAGE_V] <= 5.031039f) {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    } else {
                                        return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_VOLTAGE_V] <= 5.024543f) {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_IMU_GYRO] <= 0.033119f) {
                                        if (features[FEAT_TEMPERATURE] <= 26.841814f) {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_IMU_GYRO] <= 0.033632f) {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if (features[FEAT_VOLTAGE_V] <= 4.997058f) {
                            if (features[FEAT_IMU_ACCEL] <= 0.020675f) {
                                return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                            } else {
                                if (features[FEAT_HASH_OK] <= 0.500000f) {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_IMU_GYRO] <= 0.042047f) {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    } else {
                                        return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                    }
                                }
                            }
                        } else {
                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                        }
                    }
                } else {
                    if (features[FEAT_VOLTAGE_V] <= 4.908628f) {
                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                    } else {
                        if (features[FEAT_CURRENT_MA] <= 202.546791f) {
                            if (features[FEAT_IMU_GYRO] <= 0.048960f) {
                                if (features[FEAT_CURRENT_MA] <= 188.897812f) {
                                    if (features[FEAT_CURRENT_MA] <= 188.443428f) {
                                        return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                    } else {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    if (features[FEAT_IMU_ACCEL] <= 0.046796f) {
                                        if (features[FEAT_HASH_OK] <= 0.500000f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                    }
                                }
                            } else {
                                return 0;  // Normal Operation (confidence: 100%, samples: 1)
                            }
                        } else {
                            if (features[FEAT_IMU_GYRO] <= 0.026653f) {
                                if (features[FEAT_IMU_GYRO] <= 0.026251f) {
                                    if (features[FEAT_CURRENT_MA] <= 202.589539f) {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_IMU_ACCEL] <= 0.001730f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_VOLTAGE_V] <= 4.949203f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (features[FEAT_HASH_OK] <= 0.500000f) {
                if (features[FEAT_CURRENT_MA] <= 207.771851f) {
                    if (features[FEAT_VOLTAGE_V] <= 4.930155f) {
                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                    } else {
                        if (features[FEAT_IMU_GYRO] <= 0.031549f) {
                            if (features[FEAT_TEMPERATURE] <= 27.873808f) {
                                if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                    if (features[FEAT_CURRENT_MA] <= 205.696976f) {
                                        if (features[FEAT_IMU_GYRO] <= 0.022863f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    if (features[FEAT_CURRENT_MA] <= 205.035576f) {
                                        if (features[FEAT_IMU_ACCEL] <= 0.023537f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                }
                            } else {
                                if (features[FEAT_IMU_ACCEL] <= 0.032734f) {
                                    if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                        if (features[FEAT_CURRENT_MA] <= 206.234413f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                }
                            }
                        } else {
                            if (features[FEAT_TEMPERATURE] <= 27.589096f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.038977f) {
                                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                } else {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                    if (features[FEAT_IMU_GYRO] <= 0.032292f) {
                                        if (features[FEAT_IMU_GYRO] <= 0.031812f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 4;  // Firmware Tampering (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_IMU_ACCEL] <= 0.017693f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    }
                                } else {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                }
                            }
                        }
                    }
                } else {
                    return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                }
            } else {
                if (features[FEAT_IMU_ACCEL] <= 0.026379f) {
                    if (features[FEAT_IMU_GYRO] <= 0.024027f) {
                        if (features[FEAT_RF_FLAG] <= 0.500000f) {
                            if (features[FEAT_VOLTAGE_V] <= 4.999439f) {
                                if (features[FEAT_VOLTAGE_V] <= 4.960745f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_TEMPERATURE] <= 27.788760f) {
                                        if (features[FEAT_CURRENT_MA] <= 196.432579f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_CURRENT_MA] <= 196.797913f) {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    }
                                }
                            } else {
                                if (features[FEAT_IMU_GYRO] <= 0.020371f) {
                                    if (features[FEAT_CURRENT_MA] <= 198.914391f) {
                                        if (features[FEAT_IMU_GYRO] <= 0.018438f) {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_CURRENT_MA] <= 202.334129f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    if (features[FEAT_TEMPERATURE] <= 27.859866f) {
                                        if (features[FEAT_TEMPERATURE] <= 27.632362f) {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    } else {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    }
                                }
                            }
                        } else {
                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                        }
                    } else {
                        if (features[FEAT_VOLTAGE_V] <= 4.972598f) {
                            if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.014233f) {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_IMU_ACCEL] <= 0.026026f) {
                                        return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                    } else {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    }
                                }
                            } else {
                                return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                            }
                        } else {
                            if (features[FEAT_TEMPERATURE] <= 27.027088f) {
                                if (features[FEAT_CURRENT_MA] <= 204.839241f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                    if (features[FEAT_TEMPERATURE] <= 27.838487f) {
                                        return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_VOLTAGE_V] <= 5.006546f) {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        }
                                    }
                                } else {
                                    if (features[FEAT_CURRENT_MA] <= 198.019432f) {
                                        return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_VOLTAGE_V] <= 4.986492f) {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        } else {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 0%, samples: 1)
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    if (features[FEAT_IMU_ACCEL] <= 0.036151f) {
                        if (features[FEAT_IMU_GYRO] <= 0.011344f) {
                            if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                if (features[FEAT_TEMPERATURE] <= 27.970362f) {
                                    if (features[FEAT_CURRENT_MA] <= 195.257553f) {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_CURRENT_MA] <= 197.666405f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        }
                                    }
                                } else {
                                    if (features[FEAT_IMU_ACCEL] <= 0.028746f) {
                                        return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_IMU_GYRO] <= 0.004432f) {
                                            return 4;  // Firmware Tampering (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    }
                                }
                            } else {
                                return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                            }
                        } else {
                            if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                if (features[FEAT_IMU_ACCEL] <= 0.036055f) {
                                    if (features[FEAT_CURRENT_MA] <= 209.846214f) {
                                        if (features[FEAT_IMU_ACCEL] <= 0.032892f) {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                    }
                                } else {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                }
                            } else {
                                if (features[FEAT_TEMPERATURE] <= 27.689647f) {
                                    return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                } else {
                                    if (features[FEAT_VOLTAGE_V] <= 4.975593f) {
                                        return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                    } else {
                                        if (features[FEAT_IMU_GYRO] <= 0.026571f) {
                                            return 5;  // Unauthorized Wireless Signal (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if (features[FEAT_IMU_GYRO] <= 0.006889f) {
                            if (features[FEAT_IMU_ACCEL] <= 0.042721f) {
                                return 0;  // Normal Operation (confidence: 100%, samples: 1)
                            } else {
                                return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                            }
                        } else {
                            if (features[FEAT_IMU_GYRO] <= 0.019760f) {
                                if (features[FEAT_IMU_GYRO] <= 0.019739f) {
                                    if (features[FEAT_RF_FLAG] <= 0.500000f) {
                                        if (features[FEAT_CURRENT_MA] <= 212.514946f) {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 0%, samples: 1)
                                        }
                                    } else {
                                        if (features[FEAT_TEMPERATURE] <= 27.673459f) {
                                            return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                        } else {
                                            return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                                        }
                                    }
                                } else {
                                    return 0;  // Normal Operation (confidence: 100%, samples: 1)
                                }
                            } else {
                                return 1;  // Enclosure Breach (confidence: 100%, samples: 1)
                            }
                        }
                    }
                }
            }
        }
    } else {
        if (features[FEAT_IMU_GYRO] <= 0.112115f) {
            if (features[FEAT_TEMPERATURE] <= 28.559549f) {
                return 2;  // Rogue Component / Electrical Tampering (confidence: 100%, samples: 1)
            } else {
                if (features[FEAT_TEMPERATURE] <= 28.560596f) {
                    return 3;  // Unauthorized Movement (confidence: 100%, samples: 1)
                } else {
                    return 2;  // Rogue Component / Electrical Tampering (confidence: 100%, samples: 1)
                }
            }
        } else {
            return 3;  // Unauthorized Movement (confidence: 100%, samples: 1)
        }
    }
}

/* ── Class Name Lookup ───────────────────── */
/**
 * Get the human-readable name for a class ID.
 *
 * @param class_id  Class ID returned by edge_classify().
 * @return          Null-terminated string with the class name.
 */
static inline const char* edge_class_name(int class_id) {
    switch (class_id) {
        case 0: return "Normal Operation";
        case 1: return "Enclosure Breach";
        case 2: return "Rogue Component / Electrical Tampering";
        case 3: return "Unauthorized Movement";
        case 4: return "Firmware Tampering";
        case 5: return "Unauthorized Wireless Signal";
        default: return "Unknown";
    }
}

/* ── Convenience: Is Tampered? ───────────── */
/**
 * Quick check: returns 1 if the classification indicates tamper, 0 if normal.
 */
static inline int edge_is_tampered(int class_id) {
    return (class_id != CLASS_NORMAL) ? 1 : 0;
}

#endif /* SECUREATTEST_EDGE_MODEL_H */
