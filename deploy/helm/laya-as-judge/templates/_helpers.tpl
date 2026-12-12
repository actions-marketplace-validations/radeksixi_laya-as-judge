{{/*
Expand the name of the chart.
*/}}
{{- define "laya-as-judge.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "laya-as-judge.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "laya-as-judge.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "laya-as-judge.labels" -}}
helm.sh/chart: {{ include "laya-as-judge.chart" . }}
{{ include "laya-as-judge.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "laya-as-judge.selectorLabels" -}}
app.kubernetes.io/name: {{ include "laya-as-judge.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Resolved ConfigMap name for sixi-scanner deterministic rules pack.
*/}}
{{- define "laya-as-judge.rulesConfigMapName" -}}
{{- if .Values.rulesConfigMap.existingConfigMap }}
{{- .Values.rulesConfigMap.existingConfigMap }}
{{- else }}
{{- printf "%s-rules" (include "laya-as-judge.fullname" .) }}
{{- end }}
{{- end }}
