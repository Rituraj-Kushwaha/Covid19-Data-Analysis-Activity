import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def add_justified_paragraph(doc, text, bold=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    if bold:
        run.bold = True
    return p

def add_code_snippet(doc, code_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.5)
    run = p.add_run(code_text)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)
    return p

def add_image_with_caption(doc, image_path, caption):
    if os.path.exists(image_path):
        doc.add_picture(image_path, width=Inches(6.0))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(caption).italic = True
    else:
        add_justified_paragraph(doc, f"[Image missing: {image_path}] - {caption}")

def main():
    doc = Document()
    
    # Force ALL styles to use black text
    for style in doc.styles:
        if hasattr(style, 'font'):
            style.font.color.rgb = RGBColor(0, 0, 0)
    
    # Set default font to Times New Roman
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    font.color.rgb = RGBColor(0, 0, 0)

    # Front Page
    for _ in range(4):
        doc.add_paragraph()

    title_fp = doc.add_paragraph()
    title_fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_fp.add_run('Data Science Activity\nCOVID-19 Analysis Project')
    run.bold = True
    run.font.size = Pt(24)

    for _ in range(3):
        doc.add_paragraph()

    team_title = doc.add_paragraph()
    team_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = team_title.add_run('Submitted By:\n')
    run2.bold = True
    run2.font.size = Pt(14)
    
    names = doc.add_paragraph()
    names.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run3 = names.add_run(
        'J Eshwar (RA2311026050001)\n'
        'Bhupender (RA2311026050004)\n'
        'Rituraj Kushwaha (RA2311026050009)\n'
        'Jay Prakash Mahto (RA2311026050071)\n'
        'Zian Rajeshkumar Surani (RA2311026050085)'
    )
    run3.font.size = Pt(14)

    for _ in range(4):
        doc.add_paragraph()

    class_p = doc.add_paragraph()
    class_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run4 = class_p.add_run('Class: III AIML B')
    run4.bold = True
    run4.font.size = Pt(14)

    for _ in range(2):
        doc.add_paragraph()

    uni_p = doc.add_paragraph()
    uni_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run5 = uni_p.add_run('SRM Institute of Science and Technology Tiruchirappalli')
    run5.bold = True
    run5.font.size = Pt(16)

    doc.add_page_break()

    # Main Report Title
    title = doc.add_heading('Data Science Final Project: Detailed COVID-19 Analysis', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 1. Introduction
    doc.add_heading('1. Introduction', level=1)
    add_justified_paragraph(doc, "For this project, I chose to analyze the COVID-19 pandemic using the dataset provided by Our World in Data (OWID). My primary objective was to take a raw, real-world dataset and apply the core data science concepts taught in our syllabus (Unit I and Unit II). This involved writing a complete Python pipeline using pandas, numpy, and matplotlib.")
    add_justified_paragraph(doc, "Throughout this report, I will detail exactly how I handled the massive volume of data, cleaned the missing values, detected mathematical anomalies, and generated 17 specific visualizations to uncover the pandemic's trajectory, the global vaccination rollout, and the underlying socioeconomic factors driving case fatality ratios. I have also included the actual Python code snippets I wrote to accomplish these tasks.")

    # 2. Objectives
    doc.add_heading('2. Objectives', level=1)
    objectives = [
        ("Data Acquisition: ", "Download and parse the raw CSV file using pandas, utilizing schema pruning to load only necessary features."),
        ("Handling Large Data: ", "Implement numeric downcasting and optimized data types to drastically reduce memory usage and prevent out-of-memory errors on my local machine."),
        ("Data Cleaning and Wrangling: ", "Apply advanced missing data imputation (forward fill, interpolation) and merge multiple sub-datasets accurately."),
        ("Standardization and Outliers: ", "Use robust statistics like the Median Absolute Deviation (MAD) to detect anomalies, and winsorize extreme outliers so they don't skew the visualizations."),
        ("Visual Analytics: ", "Generate comprehensive graphs that tell the full story of the pandemic, spanning absolute numbers to demographic correlations.")
    ]
    for bold_text, normal_text in objectives:
        p = doc.add_paragraph(style='List Bullet')
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(bold_text).bold = True
        p.add_run(normal_text)

    # 3. Data Steps (Unit I)
    doc.add_heading('3. Data Steps (Unit I Concepts)', level=1)
    
    doc.add_heading('3.1 Data Acquisition and Handling Large Volumes', level=2)
    add_justified_paragraph(doc, "The OWID dataset is massive, containing millions of individual data points. If I tried to load it entirely into memory at once using the default pandas settings, it could easily crash my environment. To prevent this, I used two techniques: schema pruning and numeric downcasting.")
    add_justified_paragraph(doc, "Schema pruning means I defined exactly which columns I needed in a list before loading the file. Downcasting means I told pandas to use smaller data types (like float32 instead of float64) which takes up half the memory. Here is the code I used to do this efficiently:")
    
    add_code_snippet(doc, 'def load_raw_data() -> pd.DataFrame:\n'
                          '    dtypes = {\n'
                          '        "total_cases": "float32",\n'
                          '        "new_cases": "float32",\n'
                          '        # ... other columns scaled down ...\n'
                          '    }\n'
                          '    df = pd.read_csv(\n'
                          '        RAW_DATA_PATH,\n'
                          '        usecols=columns_to_load,\n'
                          '        dtype=dtypes\n'
                          '    )\n'
                          '    return df')

    doc.add_heading('3.2 Using NumPy and Pandas', level=2)
    add_justified_paragraph(doc, "I relied on pandas for almost all the structural manipulation and numpy for mathematical calculations. For example, when calculating the Case Fatality Ratio (deaths divided by cases), dividing by zero will throw an error or result in infinity. I used numpy's np.where to safely calculate this:")
    
    add_code_snippet(doc, 'country_summary["case_fatality_ratio"] = np.where(\n'
                          '    country_summary["total_cases_clean"] > 0,\n'
                          '    country_summary["total_deaths_clean"] / country_summary["total_cases_clean"],\n'
                          '    0.0\n'
                          ')')

    # 4. Analysis Steps (Unit II)
    doc.add_heading('4. Analysis Steps (Unit II Concepts)', level=1)
    
    doc.add_heading('4.1 Data Wrangling: Combine, Merge, and Reindex', level=2)
    add_justified_paragraph(doc, "The data came as one giant table. To practice relational database concepts, I broke it down into smaller tables based on themes: cases, policies, and vaccines. Then, I merged them back together using the iso_code and date. I used an outer join to make sure I didn't lose any data.")
    
    add_code_snippet(doc, 'merged_df = cases_df.merge(\n'
                          '    vax_df, on=["iso_code", "date"], how="outer"\n'
                          ').merge(\n'
                          '    policy_df, on=["iso_code", "date"], how="outer"\n'
                          ')')
                          
    add_justified_paragraph(doc, "I also noticed that some countries didn't report data every single day, leaving gaps in the timeline. I fixed this by grouping the data by country and reindexing it against a complete daily calendar.")

    doc.add_heading('4.2 Data Cleaning & Handling Missing Data', level=2)
    add_justified_paragraph(doc, "Handling missing values was a major part of the project. I couldn't just drop missing rows because I would lose too much valuable information. I used three different methods depending on what made logical sense for the variable:")
    
    add_justified_paragraph(doc, "1. Forward Filling: I used this for static demographic data like median age and hospital beds, since those don't change daily.")
    add_code_snippet(doc, 'dated_cleaned[static_cols] = dated_cleaned.groupby("iso_code")[static_cols].ffill().bfill()')
    
    add_justified_paragraph(doc, "2. Cumulative Maximums: For columns tracking total cumulative numbers (like total cases), the numbers can never realistically decrease. Sometimes an error in reporting made the numbers drop. I fixed this by forcing the column to only accept the maximum value seen so far.")
    add_code_snippet(doc, 'dated_cleaned[cumulative_cols] = dated_cleaned.groupby("iso_code")[cumulative_cols].cummax()')
    
    add_justified_paragraph(doc, "3. Interpolation: For continuous rates like the reproduction rate, I used linear interpolation to draw a straight line between missing days.")
    add_code_snippet(doc, 'dated_cleaned[rate_cols] = dated_cleaned.groupby("iso_code")[rate_cols].apply(\n'
                          '    lambda x: x.interpolate(method="linear")\n'
                          ')')
                          
    add_image_with_caption(doc, 'visuals/missingness_before_after.png', 'Figure 1: Missing values before and after I applied my pandas imputation code.')

    doc.add_heading('4.3 Noise, Anomalies, and Outliers', level=2)
    add_justified_paragraph(doc, "Sometimes countries dumped a massive backlog of uncounted cases on a single day. This created artificial spikes that ruined the visualizations. To detect these, I couldn't use a simple mean because the spike itself would pull the mean up. Instead, I used a robust statistic called the Median Absolute Deviation (MAD) on the logarithm of the cases to find a Modified Z-score.")
    
    add_code_snippet(doc, 'log_s = np.log1p(group_s)\n'
                          'median = log_s.median()\n'
                          'mad = (log_s - median).abs().median()\n'
                          'mod_z = 0.6745 * (log_s - median) / mad')
                          
    add_justified_paragraph(doc, "If the modified z-score was higher than 5, I flagged that day as an anomaly. To prevent these massive spikes from squashing the rest of my graphs, I winsorized the data, capping all values at the 99.5th percentile.")
    
    add_image_with_caption(doc, 'visuals/top_anomaly_countries.png', 'Figure 2: The countries that had the most algorithmically flagged data anomalies due to backlog dumping.')

    doc.add_heading('4.4 Feature Correlation', level=2)
    add_justified_paragraph(doc, "Before jumping into scatter plots, I generated a Pearson correlation matrix. By calling pandas .corr(), I got a quick numerical overview of how variables like stringency, vaccination rate, and case fatality ratio interact globally.")
    
    add_code_snippet(doc, 'corr = key_indicators.corr()\n'
                          'sns.heatmap(corr, annot=True, cmap="coolwarm")')
    
    add_image_with_caption(doc, 'visuals/key_indicator_correlation_heatmap.png', 'Figure 3: Heatmap showing how different variables logically correlate with each other.')

    # 5. Results
    doc.add_heading('5. Results and Visualizations', level=1)
    add_justified_paragraph(doc, "After the extensive data wrangling, I used matplotlib and seaborn to visualize the clean dataset. Here are the 17 graphs generated by the pipeline.")

    doc.add_heading('5.1 The Trajectory and Spread of the Pandemic', level=2)
    add_justified_paragraph(doc, "I plotted the global cumulative cases to see the overall scale, and then broke it down by month to identify the distinct waves of different variants spreading across the globe.")
    
    add_image_with_caption(doc, 'visuals/global_cumulative_spread.png', 'Figure 4: Global total cases and deaths over time.')
    add_image_with_caption(doc, 'visuals/global_monthly_cases_deaths_trend.png', 'Figure 5: Global monthly new cases and deaths, showing distinct cyclical waves.')
    add_image_with_caption(doc, 'visuals/continent_monthly_case_trends.png', 'Figure 6: Monthly new cases broken down by continent.')
    add_image_with_caption(doc, 'visuals/top10_total_cases.png', 'Figure 7: The 10 countries with the highest absolute total cases.')

    doc.add_heading('5.2 Geographic Distribution and Case Burden', level=2)
    add_justified_paragraph(doc, "Since population sizes vary wildly, evaluating absolute numbers is misleading. I calculated the cases per million people. Figure 8 is a boxplot showing the distribution of this normalized case burden across different continents on a logarithmic scale.")
    
    add_image_with_caption(doc, 'visuals/continent_case_burden_boxplot.png', 'Figure 8: Boxplot of cases per million mapped by continent.')

    doc.add_heading('5.3 Global Vaccine Rollout', level=2)
    add_justified_paragraph(doc, "Figure 9 shows how quickly the world reached billions of fully vaccinated people. Figure 10 compares how different continents performed. Figure 11 is a scatter plot mapping vaccination coverage against the death burden, clearly showing a negative correlation where higher vaccination rates generally match lower death burdens.")

    add_image_with_caption(doc, 'visuals/global_vaccine_rollout.png', 'Figure 9: The global timeline of people becoming fully vaccinated.')
    add_image_with_caption(doc, 'visuals/continent_vaccination_coverage.png', 'Figure 10: Final vaccination coverage (per hundred people) separated by continent.')
    add_image_with_caption(doc, 'visuals/vaccination_vs_death_burden_scatter.png', 'Figure 11: Vaccination coverage plotted against total death burden.')

    doc.add_heading('5.4 Health and Demographic Drivers', level=2)
    add_justified_paragraph(doc, "To find what demographics influenced mortality, I plotted total deaths per million against several factors. Figure 12 shows countries with an older median age tended to have a higher death burden. Figure 13 compares hospital beds per thousand people to the death rate. Figure 14 shows a very strong relationship between high test positivity rates and high mortality.")

    add_image_with_caption(doc, 'visuals/death_driver_median_age_scatter.png', 'Figure 12: Median age vs. total deaths per million.')
    add_image_with_caption(doc, 'visuals/death_driver_hospital_beds_scatter.png', 'Figure 13: Hospital beds per thousand vs. total deaths per million.')
    add_image_with_caption(doc, 'visuals/death_driver_positive_rate_scatter.png', 'Figure 14: Test positivity rate vs. total deaths per million.')
    add_image_with_caption(doc, 'visuals/death_driver_vaccination_scatter.png', 'Figure 15: Vaccination coverage vs. total deaths per million.')

    doc.add_heading('5.5 Policy and the Economy', level=2)
    add_justified_paragraph(doc, "Lastly, I investigated government policies and economics. Figure 16 uses a hexbin plot to compare the Government Stringency Index (how strict lockdowns were) against the viral reproduction rate (R0). Figure 17 checks if a country's wealth (GDP per capita) had a noticeable impact on its Case Fatality Ratio.")

    add_image_with_caption(doc, 'visuals/stringency_vs_reproduction.png', 'Figure 16: Hexbin density plot of government stringency vs. viral reproduction rate.')
    add_image_with_caption(doc, 'visuals/gdp_vs_cfr_scatter.png', 'Figure 17: GDP per capita mapped against the Case Fatality Ratio.')

    # 6. Conclusion
    doc.add_heading('6. Conclusion', level=1)
    add_justified_paragraph(doc, "Overall, this project provided an excellent opportunity to apply the core data science concepts from the syllabus to a complex, messy dataset. By leveraging pandas and numpy, I was able to efficiently read large data, handle complex missing value scenarios using interpolation and cumulative fills, detect mathematical anomalies, and merge disparate tables.")
    add_justified_paragraph(doc, "The most challenging aspect was undeniably the data cleaning—but writing robust code to handle those edge cases made it possible to generate these 17 clear, accurate visualizations that effectively tell the statistical story of the COVID-19 pandemic.")

    # Save
    report_path = os.path.join('report', 'Detailed_Final_Project_Report_FrontPage.docx')
    doc.save(report_path)
    print(f"Report saved to {report_path}")

if __name__ == '__main__':
    main()
