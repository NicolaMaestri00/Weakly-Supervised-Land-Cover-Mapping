"""Dataset for Experiments."""

import numpy as np
import torch
from torch.utils.data import Dataset


class WeakSupervision_DS(Dataset):
    """Dataset for handling Weak Supervision data."""

    def __init__(
        self,
        data_windows: np.ndarray,
        hrlc_windows: np.ndarray,
        wc_windows: np.ndarray,
        bm_windows: np.ndarray,
        osm_windows: np.ndarray,
        canopy_windows: np.ndarray,
        hrlc_mapper_fine: dict,
        hrlc_mapper_inter: dict,
        hrlc_mapper_coarse: dict,
        wc_mapper_fine: dict,
        wc_mapper_inter: dict,
        wc_mapper_coarse: dict,
        bm_mapper_fine: dict,
        bm_mapper_inter: dict,
        bm_mapper_coarse: dict,
    ):
        self.data = data_windows
        self.hrcl = hrlc_windows
        self.wc = wc_windows
        self.bm = bm_windows
        self.osm = osm_windows
        self.canopy = canopy_windows

        self.num_row = hrlc_windows.shape[0]
        self.num_col = hrlc_windows.shape[1]

        self.no_data_value = 255
        hrlc_mapper_fine[self.no_data_value] = 255
        hrlc_mapper_inter[self.no_data_value] = 255
        hrlc_mapper_coarse[self.no_data_value] = 255
        wc_mapper_fine[self.no_data_value] = 255
        wc_mapper_inter[self.no_data_value] = 255
        wc_mapper_coarse[self.no_data_value] = 255
        bm_mapper_fine[self.no_data_value] = 255
        bm_mapper_inter[self.no_data_value] = 255
        bm_mapper_coarse[self.no_data_value] = 255

        self.hrlc_mapper_fine = np.zeros(max(hrlc_mapper_fine.keys()) + 1, dtype=int)
        self.hrlc_mapper_fine[list(hrlc_mapper_fine.keys())] = list(
            hrlc_mapper_fine.values()
        )
        self.hrlc_mapper_inter = np.zeros(max(hrlc_mapper_inter.keys()) + 1, dtype=int)
        self.hrlc_mapper_inter[list(hrlc_mapper_inter.keys())] = list(
            hrlc_mapper_inter.values()
        )
        self.hrlc_mapper_coarse = np.zeros(
            max(hrlc_mapper_coarse.keys()) + 1, dtype=int
        )
        self.hrlc_mapper_coarse[list(hrlc_mapper_coarse.keys())] = list(
            hrlc_mapper_coarse.values()
        )

        self.wc_mapper_fine = np.zeros(max(wc_mapper_fine.keys()) + 1, dtype=int)
        self.wc_mapper_fine[list(wc_mapper_fine.keys())] = list(wc_mapper_fine.values())
        self.wc_mapper_inter = np.zeros(max(wc_mapper_inter.keys()) + 1, dtype=int)
        self.wc_mapper_inter[list(wc_mapper_inter.keys())] = list(
            wc_mapper_inter.values()
        )
        self.wc_mapper_coarse = np.zeros(max(wc_mapper_coarse.keys()) + 1, dtype=int)
        self.wc_mapper_coarse[list(wc_mapper_coarse.keys())] = list(
            wc_mapper_coarse.values()
        )

        self.bm_mapper_fine = np.zeros(max(bm_mapper_fine.keys()) + 1, dtype=int)
        self.bm_mapper_fine[list(bm_mapper_fine.keys())] = list(bm_mapper_fine.values())
        self.bm_mapper_inter = np.zeros(max(bm_mapper_inter.keys()) + 1, dtype=int)
        self.bm_mapper_inter[list(bm_mapper_inter.keys())] = list(
            bm_mapper_inter.values()
        )
        self.bm_mapper_coarse = np.zeros(max(bm_mapper_coarse.keys()) + 1, dtype=int)
        self.bm_mapper_coarse[list(bm_mapper_coarse.keys())] = list(
            bm_mapper_coarse.values()
        )

    def __len__(self):
        return self.num_row * self.num_col

    def __getitem__(self, idx):
        # Map flat index to 2D indices (row, col)
        row = idx // self.num_col
        col = idx % self.num_col

        # Sentinel-2 data normalized
        s2_tensor = torch.tensor(self.data[row, col].astype(np.float32)) / 10000
        # Add NDVI = (NIR - RED) / (NIR + RED + eps)
        ndvi = (s2_tensor[:, 3, :, :] - s2_tensor[:, 2, :, :]) / (
            s2_tensor[:, 3, :, :] + s2_tensor[:, 2, :, :] + 1e-10
        )
        ndvi = torch.clamp(ndvi, -1, 1).unsqueeze(1)
        # Add NDWI = (GREEN - NIR) / (GREEN + NIR + eps)
        ndwi = (s2_tensor[:, 1, :, :] - s2_tensor[:, 3, :, :]) / (
            s2_tensor[:, 1, :, :] + s2_tensor[:, 3, :, :] + 1e-10
        )
        ndwi = torch.clamp(ndwi, -1, 1).unsqueeze(1)
        s2_tensor = torch.cat((s2_tensor, ndvi, ndwi), dim=1)

        # HRLC labels
        hrlc_tensor = np.full(self.hrcl.shape[2:], self.no_data_value, dtype=np.int64)
        hrlc_tensor[2:-2, 2:-2] = self.hrcl[row, col, 2:-2, 2:-2]
        hrlc_fine = torch.from_numpy(self.hrlc_mapper_fine[hrlc_tensor])
        hrlc_inter = torch.from_numpy(self.hrlc_mapper_inter[hrlc_tensor])
        hrlc_coarse = torch.from_numpy(self.hrlc_mapper_coarse[hrlc_tensor])

        # WorldCover labels
        wc_tensor = np.full(self.wc.shape[2:], self.no_data_value, dtype=np.int64)
        wc_tensor[2:-2, 2:-2] = self.wc[row, col, 2:-2, 2:-2]
        wc_fine = torch.from_numpy(self.wc_mapper_fine[wc_tensor])
        wc_inter = torch.from_numpy(self.wc_mapper_inter[wc_tensor])
        wc_coarse = torch.from_numpy(self.wc_mapper_coarse[wc_tensor])

        # BioMass labels
        bm_tensor = np.full(self.bm.shape[2:], self.no_data_value, dtype=np.int64)
        bm_tensor[2:-2, 2:-2] = self.bm[row, col, 2:-2, 2:-2]
        bm_fine = torch.from_numpy(self.bm_mapper_fine[bm_tensor])
        bm_inter = torch.from_numpy(self.bm_mapper_inter[bm_tensor])
        bm_coarse = torch.from_numpy(self.bm_mapper_coarse[bm_tensor])

        # Agreement Mask HRLC, WC, BM on coarse level
        agreement_mask = ((hrlc_coarse == bm_coarse) | (wc_coarse == bm_coarse)).long()
        hrlc_coarse[agreement_mask == 0] = self.no_data_value
        hrlc_inter[agreement_mask == 0] = self.no_data_value
        hrlc_fine[agreement_mask == 0] = self.no_data_value
        wc_coarse[agreement_mask == 0] = self.no_data_value
        wc_inter[agreement_mask == 0] = self.no_data_value
        wc_fine[agreement_mask == 0] = self.no_data_value
        bm_coarse[agreement_mask == 0] = self.no_data_value
        bm_inter[agreement_mask == 0] = self.no_data_value
        bm_fine[agreement_mask == 0] = self.no_data_value

        # OSM labels
        osm_tensor = np.full(self.osm.shape[2:], self.no_data_value, dtype=np.int64)
        osm_tensor[2:-2, 2:-2] = self.osm[row, col, 2:-2, 2:-2]
        osm_tensor = torch.from_numpy(osm_tensor)

        # Canopy Height labels
        canopy_tensor = np.full(
            self.canopy.shape[2:], -1.0, dtype=np.float32  # Changed to -1.0
        )
        canopy_tensor[2:-2, 2:-2] = self.canopy[row, col, 2:-2, 2:-2].astype(np.float32)
        canopy_tensor = torch.from_numpy(canopy_tensor)

        sample = {
            "s2": s2_tensor,
            "hrlc_coarse": hrlc_coarse,
            "hrlc_inter": hrlc_inter,
            "hrlc_fine": hrlc_fine,
            "wc_coarse": wc_coarse,
            "wc_inter": wc_inter,
            "wc_fine": wc_fine,
            "bm_coarse": bm_coarse,
            "bm_inter": bm_inter,
            "bm_fine": bm_fine,
            "osm": osm_tensor,
            "canopy": canopy_tensor,
        }
        return sample
