# Component cost reference snapshot

**Lookup date:** 2026-12-10

**Prices:** DigiKey US, one-piece cut-tape listings in USD

**Performance data:** existing PTB-XL 1.0.3 fold-10 ADC sweeps at 100 Hz and 500 Hz

## Method

This analysis joins the archived ideal-quantizer model results at 8, 12, and 16
bits with one current, single-piece ADC listing per nominal resolution. It also
records two amplifier reference parts named by the simulator: the integrated
AD8232 ECG front end and the separate INA333 instrumentation amplifier.

Prices and stock are time-sensitive. The saved snapshot includes the product
links, listed price, package body size, typical supply-current or mode-specific
power figures, and the assumptions used for calculated power. It does not include
shipping, tax, duties, reel fees, or assembly labor.

Run the analysis from the repository root with:

    python analysis/plot_component_cost_frontier.py

This writes analysis/component_cost_frontier_metrics.json and PNG/PDF versions
of the figure under figures/component_cost_frontier/.

## Results

The listed 12-bit ADS1015 was $4.10 per piece, compared with $4.57 for the
8-bit ADS7830 and $7.06 for the 16-bit ADS1115. The 12-bit and 16-bit simulated
mean macro-AUROCs were nearly identical at both rates. All 8-, 12-, and 16-bit
mean results passed the existing relative 1% gate at 100 Hz and 500 Hz.

This is a component shortlist, not a complete AFE cost result. The ADC sweep uses
an ideal quantizer, not any of the named ADCs. The AD8232 and INA333 do not
implement equivalent circuits. The power figures use different operating-mode
assumptions, and package body area excludes pads and the rest of the board.
Exact hardware sample rates, filter behavior, analog input range, noise, ADC
linearity, microcontroller power, and full BOM cost have not been tested here.

## Sources

- AD8232 [datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/ad8232.pdf) and [DigiKey listing](https://www.digikey.com/en/products/detail/analog-devices-inc/AD8232ACPZ-R7/3758432)
- INA333 [TI product and data sheet](https://www.ti.com/product/INA333) and [DigiKey listing](https://www.digikey.com/en/products/detail/texas-instruments/INA333AIDGKT/1888785)
- ADS7830 [TI data sheet](https://www.ti.com/lit/ds/symlink/ads7830.pdf) and [DigiKey listing](https://www.digikey.com/en/products/detail/texas-instruments/ADS7830IPWR/2254775)
- ADS1015 [TI data sheet](https://www.ti.com/lit/ds/symlink/ads1015.pdf) and [DigiKey listing](https://www.digikey.com/en/products/detail/texas-instruments/ADS1015IDGST/2174980)
- ADS1115 [TI data sheet](https://www.ti.com/lit/ds/symlink/ads1115.pdf) and [DigiKey listing](https://www.digikey.com/en/products/detail/texas-instruments/ADS1115IDGST/2123284)

The parameter-to-source audit and model limits are in [datasheets.md](../../datasheets.md).

## Reproducible output

- Component specifications and price snapshot:
  analysis/component_cost_reference_points.json
- Joined performance and component data:
  analysis/component_cost_frontier_metrics.json
- Figure:
  figures/component_cost_frontier/ptbxl_adc_component_cost.png
