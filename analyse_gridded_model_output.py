import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyse_outputs(gparti_output_f, year):
    # Set the style for seaborn plots
    sns.set(style="white")

    # Define color maps
    cmap_biomass = sns.color_palette("turbo", as_cmap=True)
    cmap_yield = sns.color_palette("turbo", as_cmap=True)
    cmap_hi = sns.color_palette("turbo", as_cmap=True)
    cmap_anthesis = sns.color_palette("turbo", as_cmap=True)
    cmap_maturity = sns.color_palette("turbo", as_cmap=True)

    # Create subplots
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(15, 10))

    # Biomass plot
    sns.heatmap(data=gparti_output_f.pivot(columns=["lon.y", "lon.x", "lat.1"]), ax=axs[0, 0], cmap=cmap_biomass, vmin=15, vmax=18)
    axs[0, 0].set_title('Biomass')

    # Yield plot
    sns.heatmap(data=gparti_output_f.pivot(columns=["lon.y", "lon.x", "lat.2"]), ax=axs[0, 1], cmap=cmap_yield, vmin=6, vmax=9)
    axs[0, 1].set_title('Yield')

    # HI plot
    sns.heatmap(data=gparti_output_f.pivot(columns=["lon.y", "lon.x", "lat.3"]), ax=axs[0, 2], cmap=cmap_hi, vmin=0.42, vmax=0.52)
    axs[0, 2].set_title('Harvest Index')

    # Anthesis plot
    sns.heatmap(data=gparti_output_f.pivot(columns=["lon.y", "lon.x", "lat.4"]), ax=axs[1, 0], cmap=cmap_anthesis, vmin=100, vmax=110)
    axs[1, 0].set_title('Anthesis')

    # Maturity plot
    sns.heatmap(data=gparti_output_f.pivot(columns=["lon.y", "lon.x", "lat.5"]), ax=axs[1, 1], cmap=cmap_maturity, vmin=150, vmax=170)
    axs[1, 1].set_title('Maturity')

    # Hide the last subplot
    axs[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(f"./results/Model_run_UK_{year}.png")
    plt.show()
