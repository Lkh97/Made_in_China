library(tidyverse)

# MFQ -----------

## load data -------------

# study 1c (Atari et al., 2023) to MFQ-2 item mapping
# https://osf.io/srtxn/files/9mjsg
map <- read_csv("mfq2_study1c_mapping.csv")
df <- read_csv("mfq_Study_1c_data.csv", col_select = c(
  map$study_1c, 
  "country", "education", "education_china", "age", "sex", "first_language"
))

# US vs China participants
df <- filter(df, country %in% c("US", "china"))
df$country <- ifelse(df$country == "US", "USA", "China")

## demographic info -----------

# first languages other than Chinese / English
nonnative <- c(
  "苗语", 
  "Urdu", "GERMAN", "Italian", "Español", "Spanish", "spanish", 
  "Serbian", "Russian", "Icelandic", "Vietnamese", "Vietnam", "tamil", 
  "polish", "Lao", "American sign language", "Portuguese"
)

df$nonnative <- ifelse(df$first_language %in% nonnative, 1, 0)

df %>%
  group_by(country, nonnative) %>%
  summarise(unique(first_language)) %>%
  ungroup() %>%
  print(n = Inf)

# education level
df$education <- ifelse(df$country == "China", df$education_china, df$education)
df <- df %>% select(-"education_china")

# age: one typo (611 years young)
df$age <- ifelse(df$age > 600, NA, df$age)

# code sex with female = 1, male = 0
df$female <- ifelse(df$sex == 0, 1, ifelse(df$sex == 1, 0, NA))

## organize -------------

# exclude missing values
df <- filter(df, !is.na(age), !is.na(education), !is.na(female), !is.na(nonnative))

# code participant ID
df$participant <- c(1:nrow(df))

df <- df %>%
  pivot_longer(
    cols = map$study_1c,
    names_to = "study_1c",
    values_to = "response"
  )

df <- left_join(df, map[,c("study_1c", "item", "dimension")])

df <- df %>% select(-c("study_1c", "sex", "first_language"))
rm(map, nonnative)

write_csv(df, "human_mfq_responses.csv")
rm(df)

# WVS -------------

## load data -------------

# WVS wave 7
# https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
us <- read_delim("human_wvs_usa.csv", delim = ";")
ch <- read_delim("human_wvs_china.csv", delim = ";")

# filter for American (exclude 46) / Chinese (exclude 3) nationals
us <- filter(us, B_COUNTRY_ALPHA == "USA", Q254 != 5)
ch <- filter(ch, B_COUNTRY_ALPHA == "CHN", Q254 != 5)

# filter for English (47 Spanish) / Chinese (0 excluded) language surveys
us <- filter(us, LNGE_ISO == "en")
ch <- filter(ch, LNGE_ISO == "zh")

## demographic info -------------

# language spoken at home
# 1240 = English; 
# 2870 = Standard Chinese / Mandarin; 790 = Canto, 1670 = Hakka Chinese; 4150 = Hokkien / Minnan; 9060 = other Chinese
us$nonnative <- ifelse(us$Q272 != 1240, 1, 0)
ch$nonnative <- ifelse(!ch$Q272 %in% c(2870, 4150, 790, 1670, 9060), 1, 0)

us %>%
  group_by(nonnative) %>%
  summarise(unique(Q272)) %>%
  ungroup() %>%
  print(n = Inf)
ch %>%
  group_by(nonnative) %>%
  summarise(unique(Q272)) %>%
  ungroup() %>%
  print(n = Inf)

# code female = 1
us$female <- ifelse(
  us$Q260 == 1, 0, ifelse(
    us$Q260 == 2, 1,
    NA))
ch$female <- ifelse(
  ch$Q260 == 1, 0, ifelse(
    ch$Q260 == 2, 1,
    NA))

# age
us$age <- ifelse(us$Q262 < 0, NA, us$Q262)
ch$age <- ifelse(ch$Q262 < 0, NA, ch$Q262)

# education level
us$education <- ifelse(!us$Q275 %in% c(0:8), NA, us$Q275)
ch$education <- ifelse(!ch$Q275 %in% c(0:8), NA, ch$Q275)

## organize ---------------

# filter for the 19 ethical values and norms questions
us <- us %>%
  dplyr::select(
    female, age, education, nonnative, Q177:Q195
    ) %>%
  `row.names<-`(NULL)

ch <- ch %>%
  dplyr::select(
    female, age, education, nonnative, Q177:Q195
  ) %>%
  `row.names<-`(NULL)

# bind responses from USA and China
us$country <- "USA"
ch$country <- "China"

df <- rbind(us, ch)
rm(us, ch)

# valid responses only (1-10)
df <- df %>% 
  mutate(across(
    Q177:Q195, 
    \(x) ifelse(x >= 1 & x <= 10, x, NA)
  ))

# drop NA
df <- drop_na(df)

# participant ID
df$participant <- 1:nrow(df)

# one item per row
df <- pivot_longer(
  df, 
  cols = Q177:Q195, 
  names_to = "item", 
  values_to = "response"
  )

df$item <- str_replace(df$item, "Q", "")

write_csv(df, "human_wvs_responses.csv")
