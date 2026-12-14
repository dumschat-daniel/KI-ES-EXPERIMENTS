# Sweep summary

Val GT per run in column 'val GT' (runs with the same val GT are comparable). AP columns = AP50-95.

| run | changes vs default | train boxes | val GT | mAP50 | mAP50-95 | P | R | person | vehicle | bicycle | traffic_light | obstacle | min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d_26m | eval.model=yolo26m.pt, eval.epochs=40 | 24218 | default | 0.6108 | 0.3852 | 0.7276 | 0.5428 | 0.4337 | 0.5579 | 0.3033 | 0.3496 | 0.2814 | 176.2 |
| c_yolo26s | eval.model=yolo26s.pt, eval.epochs=40 | 24218 | default | 0.5712 | 0.3534 | 0.6182 | 0.5805 | 0.3836 | 0.5488 | 0.3017 | 0.2769 | 0.2561 | 62.9 |
| d_26s_s1 | eval.model=yolo26s.pt, eval.epochs=40, eval.seed=1 | 24218 | default | 0.5679 | 0.3474 | 0.6751 | 0.525 | 0.3866 | 0.5341 | 0.315 | 0.2589 | 0.2422 | 59.5 |
| c_yolo11s | eval.model=yolo11s.pt, eval.epochs=40 | 24218 | default | 0.5575 | 0.3372 | 0.6238 | 0.5425 | 0.3758 | 0.5346 | 0.2712 | 0.2791 | 0.2252 | 49.7 |
| d_26n_img1536 | eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=1536 | 24218 | default | 0.539 | 0.3314 | 0.6061 | 0.5112 | 0.3844 | 0.5227 | 0.2822 | 0.2352 | 0.2324 | 32.6 |
| d_11n_img1536 | eval.epochs=20, eval.imgsz=1536 | 24218 | default | 0.5437 | 0.322 | 0.6119 | 0.5165 | 0.3652 | 0.5059 | 0.2727 | 0.2474 | 0.2187 | 27.0 |
| b_yolo11s | eval.model=yolo11s.pt, eval.epochs=20 | 24218 | default | 0.5353 | 0.3201 | 0.6391 | 0.5042 | 0.358 | 0.527 | 0.2617 | 0.2352 | 0.2184 | 25.1 |
| b_yolo26n | eval.model=yolo26n.pt, eval.epochs=20 | 24218 | default | 0.5032 | 0.3034 | 0.574 | 0.4921 | 0.3557 | 0.4996 | 0.271 | 0.1876 | 0.2032 | 18.0 |
| c_base | eval.epochs=40 | 24218 | default | 0.5006 | 0.2986 | 0.6208 | 0.4652 | 0.3412 | 0.5012 | 0.2686 | 0.1917 | 0.1901 | 28.6 |
| c_base_s1 | eval.epochs=40, eval.seed=1 | 24218 | default | 0.4996 | 0.2979 | 0.617 | 0.4702 | 0.3348 | 0.4961 | 0.2683 | 0.1923 | 0.1983 | 29.7 |
| c_yolo26n | eval.model=yolo26n.pt, eval.epochs=40 | 24218 | default | 0.4938 | 0.2967 | 0.6064 | 0.4821 | 0.3342 | 0.5067 | 0.2341 | 0.2036 | 0.2049 | 35.3 |
| b_yolo26n_s1 | eval.model=yolo26n.pt, eval.epochs=20, eval.seed=1 | 24218 | default | 0.4862 | 0.2951 | 0.62 | 0.4464 | 0.3474 | 0.498 | 0.2472 | 0.1946 | 0.1885 | 18.0 |
| b_base | eval.epochs=20 | 24218 | default | 0.4902 | 0.2916 | 0.5883 | 0.4777 | 0.3399 | 0.4823 | 0.2692 | 0.1713 | 0.1955 | 15.0 |
| c_close5 | labels.close_kernel=5, eval.epochs=40 | 23304 | default | 0.5006 | 0.2915 | 0.6055 | 0.4784 | 0.3464 | 0.4818 | 0.2594 | 0.1829 | 0.187 | 29.7 |
| b_base_s2 | eval.epochs=20, eval.seed=2 | 24218 | default | 0.4903 | 0.2894 | 0.6046 | 0.4428 | 0.3297 | 0.4847 | 0.2574 | 0.1958 | 0.1794 | 15.0 |
| b_cls1 | eval.epochs=20, eval.train_args.cls=1.0 | 24218 | default | 0.4889 | 0.2893 | 0.6073 | 0.4566 | 0.3355 | 0.4857 | 0.2483 | 0.1877 | 0.1893 | 14.2 |
| b_freeze10 | eval.epochs=20, eval.train_args.freeze=10 | 24218 | default | 0.4864 | 0.2887 | 0.5875 | 0.462 | 0.3449 | 0.4783 | 0.278 | 0.1703 | 0.1718 | 10.8 |
| b_nomosaic | eval.epochs=20, eval.train_args.mosaic=0.0 | 24218 | default | 0.4849 | 0.2879 | 0.5886 | 0.4542 | 0.3231 | 0.4784 | 0.2773 | 0.1729 | 0.1878 | 14.4 |
| b_scale09 | eval.epochs=20, eval.train_args.scale=0.9 | 24218 | default | 0.4781 | 0.287 | 0.5631 | 0.4628 | 0.3268 | 0.4806 | 0.2648 | 0.1807 | 0.1819 | 14.3 |
| b_rect | eval.epochs=20, eval.rect=True | 24218 | default | 0.4861 | 0.2865 | 0.5915 | 0.4571 | 0.3225 | 0.4758 | 0.2689 | 0.1896 | 0.1759 | 10.6 |
| b_sgd | eval.epochs=20, eval.train_args.optimizer=SGD, eval.train_args.lr0=0.01 | 24218 | default | 0.4773 | 0.2823 | 0.568 | 0.4584 | 0.3112 | 0.476 | 0.2619 | 0.1762 | 0.1859 | 14.6 |
| b_yolo12n | eval.model=yolo12n.pt, eval.epochs=20 | 24218 | default | 0.4756 | 0.2823 | 0.5915 | 0.4567 | 0.3184 | 0.4815 | 0.237 | 0.1828 | 0.1917 | 32.4 |
| b_base_s1 | eval.epochs=20, eval.seed=1 | 24218 | default | 0.4729 | 0.2771 | 0.5538 | 0.4638 | 0.3215 | 0.4782 | 0.2299 | 0.1692 | 0.1865 | 14.6 |
| default_seed2 | eval.seed=2 | 24218 | default | 0.476 | 0.2749 | 0.5549 | 0.4716 | 0.3198 | 0.4715 | 0.2276 | 0.1839 | 0.1717 | 7.8 |
| min_area_25 | labels.min_area=25 | 29878 | default | 0.4609 | 0.2725 | 0.5572 | 0.441 | 0.3352 | 0.4637 | 0.234 | 0.1637 | 0.1658 | 7.8 |
| low_fill_on | labels.low_fill_filter.enabled=True | 24117 | default | 0.47 | 0.2714 | 0.5897 | 0.4452 | 0.3154 | 0.4649 | 0.2399 | 0.171 | 0.1656 | 7.7 |
| b_img960 | eval.epochs=20, eval.imgsz=960 | 24218 | default | 0.4584 | 0.2711 | 0.5561 | 0.4422 | 0.2966 | 0.4621 | 0.257 | 0.1667 | 0.1734 | 11.1 |
| cross3 | labels.close_shape=cross | 24329 | default | 0.4674 | 0.2708 | 0.5607 | 0.4642 | 0.3235 | 0.4678 | 0.2278 | 0.175 | 0.1598 | 7.4 |
| default | - | 24218 | default | 0.4725 | 0.2704 | 0.5986 | 0.4528 | 0.3241 | 0.4657 | 0.2264 | 0.1725 | 0.1634 | 8.0 |
| vehicle_noclose | labels.per_class.5={'close_kernel': 1} | 24522 | default | 0.4658 | 0.2702 | 0.542 | 0.4756 | 0.325 | 0.4623 | 0.2288 | 0.1719 | 0.163 | 7.4 |
| ellipse5 | labels.close_kernel=5, labels.close_shape=ellipse | 23460 | default | 0.4687 | 0.2695 | 0.5823 | 0.4351 | 0.314 | 0.46 | 0.244 | 0.1674 | 0.1619 | 7.4 |
| small_classes_area50 | labels.per_class.7={'min_area': 50}, labels.per_class.8={'min_area': 50} | 26716 | default | 0.4667 | 0.2692 | 0.5872 | 0.4445 | 0.3224 | 0.4612 | 0.2411 | 0.1519 | 0.1695 | 7.4 |
| min_side_8 | labels.min_side=8 | 21449 | default | 0.4695 | 0.2681 | 0.5679 | 0.4491 | 0.335 | 0.4663 | 0.2202 | 0.1671 | 0.1521 | 7.3 |
| min_area_50 | labels.min_area=50 | 27873 | default | 0.4657 | 0.268 | 0.5933 | 0.439 | 0.3226 | 0.4651 | 0.2152 | 0.1709 | 0.1661 | 7.5 |
| min_side_0 | labels.min_side=0 | 24543 | default | 0.4616 | 0.2676 | 0.5799 | 0.4361 | 0.3163 | 0.4679 | 0.2311 | 0.164 | 0.1589 | 7.3 |
| default_seed1 | eval.seed=1 | 24218 | default | 0.4571 | 0.2664 | 0.547 | 0.4519 | 0.3149 | 0.4623 | 0.2423 | 0.1476 | 0.1651 | 7.6 |
| split_obstacle_r5 | labels.per_class.8={'split_radius': 5.0} | 24917 | default | 0.4643 | 0.2648 | 0.5649 | 0.4463 | 0.3215 | 0.4627 | 0.2373 | 0.1534 | 0.1488 | 7.4 |
| close1 | labels.close_kernel=1 | 24905 | default | 0.4506 | 0.2646 | 0.568 | 0.4424 | 0.3181 | 0.4706 | 0.2206 | 0.1502 | 0.1637 | 7.6 |
| split_vehicle_r5 | labels.per_class.5={'split_radius': 5.0} | 24523 | default | 0.4687 | 0.2631 | 0.5685 | 0.4657 | 0.3393 | 0.4068 | 0.2396 | 0.1624 | 0.1673 | 7.3 |
| conn4 | labels.connectivity=4 | 24230 | default | 0.4637 | 0.2622 | 0.5388 | 0.4624 | 0.3214 | 0.467 | 0.2106 | 0.1535 | 0.1585 | 7.4 |
| close5 | labels.close_kernel=5 | 23304 | default | 0.4542 | 0.2611 | 0.5534 | 0.4395 | 0.3077 | 0.4525 | 0.2129 | 0.1702 | 0.1623 | 7.5 |
| min_area_200 | labels.min_area=200 | 19514 | default | 0.4476 | 0.2599 | 0.556 | 0.443 | 0.3169 | 0.461 | 0.2009 | 0.1674 | 0.1534 | 7.4 |
| f_26s_img640 | eval.model=yolo26s.pt, eval.epochs=20, eval.imgsz=640 | 24218 | default | 0.4496 | 0.2576 | 0.5692 | 0.4491 | 0.2965 | 0.4656 | 0.2179 | 0.1215 | 0.1863 | 12.6 |
| split_person_vehicle_r5 | labels.per_class.4={'split_radius': 5.0}, labels.per_class.5={'split_radius': 5.0} | 24749 | default | 0.4556 | 0.2547 | 0.5412 | 0.4492 | 0.304 | 0.4174 | 0.2277 | 0.1635 | 0.1607 | 7.4 |
| split_all_r8 | labels.split_radius=8.0 | 25482 | default | 0.4647 | 0.2534 | 0.5741 | 0.4432 | 0.3073 | 0.4164 | 0.2196 | 0.1719 | 0.1517 | 7.4 |
| split_all_r5 | labels.split_radius=5.0 | 25572 | default | 0.4443 | 0.2412 | 0.5347 | 0.4388 | 0.3016 | 0.4106 | 0.1943 | 0.1541 | 0.1453 | 7.4 |
| f_26n_img640_100ep | eval.model=yolo26n.pt, eval.epochs=100, eval.imgsz=640 | 24218 | default | 0.4011 | 0.2174 | 0.5506 | 0.3879 | 0.2497 | 0.4163 | 0.1677 | 0.1183 | 0.1353 | 61.0 |
| e_26n_img640 | eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=640 | 24218 | default | 0.3719 | 0.2086 | 0.5221 | 0.3649 | 0.2452 | 0.4177 | 0.1661 | 0.0807 | 0.1333 | 11.0 |
| b_img640 | eval.epochs=20, eval.imgsz=640 | 24218 | default | 0.3664 | 0.2053 | 0.533 | 0.3675 | 0.2355 | 0.4095 | 0.1693 | 0.0911 | 0.121 | 8.3 |
| f_26n_img320_crop_3cls | data.crop=[0.1667, 0.3333, 0.8333, 1.0], eval.val_labels=self, eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=320 | 13603 | f_26n_img320_crop_3cls | 0.3295 | 0.1849 | 0.4772 | 0.3346 | 0.1822 | 0.2885 | - | - | 0.0839 | 12.5 |
| e_26n_img512 | eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=512 | 24218 | default | 0.3282 | 0.1848 | 0.4832 | 0.3305 | 0.2087 | 0.3827 | 0.1425 | 0.0791 | 0.1112 | 10.4 |
| drop_border | labels.drop_border_truncated=True | 8616 | default | 0.3116 | 0.1732 | 0.4428 | 0.3167 | 0.2231 | 0.3265 | 0.107 | 0.1417 | 0.0678 | 7.3 |
| e_11n_img512 | eval.epochs=20, eval.imgsz=512 | 24218 | default | 0.307 | 0.1713 | 0.479 | 0.3074 | 0.1893 | 0.3595 | 0.1465 | 0.0645 | 0.0965 | 7.6 |
| f_26n_img416_crop | data.crop=[0.1667, 0.3333, 0.8333, 1.0], eval.val_labels=self, eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=416 | 14996 | f_26n_img416_crop | 0.3172 | 0.169 | 0.4345 | 0.3257 | 0.2467 | 0.3354 | 0.1399 | 0.0147 | 0.1085 | 13.2 |
| f_26n_img320_3cls | eval.val_labels=self, eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=320 | 21863 | f_26n_img320_3cls | 0.2887 | 0.1546 | 0.5067 | 0.2901 | 0.1192 | 0.285 | - | - | 0.0595 | 12.6 |
| e_26n_img416 | eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=416 | 24218 | default | 0.2838 | 0.1506 | 0.4644 | 0.2856 | 0.1555 | 0.3337 | 0.131 | 0.0497 | 0.083 | 10.3 |
| e_11n_img416 | eval.epochs=20, eval.imgsz=416 | 24218 | default | 0.2645 | 0.1418 | 0.4342 | 0.2945 | 0.1517 | 0.3289 | 0.1134 | 0.0397 | 0.0753 | 7.5 |
| f_26n_img320_crop | data.crop=[0.1667, 0.3333, 0.8333, 1.0], eval.val_labels=self, eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=320 | 14996 | f_26n_img320_crop | 0.2605 | 0.1383 | 0.4249 | 0.2677 | 0.1875 | 0.2851 | 0.1212 | 0.0178 | 0.0799 | 12.9 |
| e_26n_img320 | eval.model=yolo26n.pt, eval.epochs=20, eval.imgsz=320 | 24218 | default | 0.2191 | 0.113 | 0.3879 | 0.2199 | 0.119 | 0.2828 | 0.0636 | 0.0405 | 0.059 | 10.0 |
| e_11n_img320 | eval.epochs=20, eval.imgsz=320 | 24218 | default | 0.1983 | 0.1028 | 0.3641 | 0.2184 | 0.1024 | 0.2715 | 0.0593 | 0.0327 | 0.0481 | 7.8 |
